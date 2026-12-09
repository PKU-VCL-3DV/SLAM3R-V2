import json
import time
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from slam3r.models import inference_dtype, load_model
from slam3r.pipeline.loop import (
    apply_loop_correction,
    deferred_nonkeyframe_ids,
    detect_loop,
    loop_correction_ready,
    refine_nonkeyframes,
    repair_nonkeyframe_spikes,
)
from slam3r.pipeline.memory import (
    RetrievalBuffer,
    add_keyframe,
    anchor_masks,
    batch_pose_keyframe_decisions,
    build_anchor_views,
    direct_overlap_candidates_with_scores,
    keyframe_pose_motion,
    salad_anchor_similarity_ratio,
    select_direct_anchor,
    upload_anchor_views,
)
from slam3r.retrieval import SaladRetriever
from slam3r.utils.frames import (
    encode_tokens_batch_uint8,
    predict_i2p,
    register_batch_cached,
    register_one_cached,
)
from slam3r.utils.geometry import (
    batch_start_motion_ratio,
    geometry_scale,
    overlap_reference,
    query_overlap,
    transform_frames,
)
from slam3r.utils.io import export_results, save_frame
from slam3r.utils.source import FrameReader, open_source


@torch.inference_mode()
def run(args):
    source = open_source(args.input, args.pattern, args.replay_fps, args.video_fps)
    with FrameReader(
        source,
        args.resolutions,
        args.max_frames,
        prefetch=16,
        salad_resolution=args.salad_resolution,
    ) as reader:
        return _run(args, reader)


def _run(args, reader):
    pipeline = _Pipeline(args, reader)
    pipeline.initialize_runtime()
    with (pipeline.output / "windows.jsonl").open("w") as pipeline.events:
        pipeline.initialize_reconstruction()
        frame_id = pipeline.initial_ids[-1] + 1
        preloaded = None
        while reader.has_frame(frame_id):
            anchor_ids, reference_id, batch = pipeline.select_anchors(frame_id, preloaded)
            pipeline.prepare_anchors(anchor_ids, reference_id)
            preloaded = pipeline.collect_batch(batch)
            predictions = pipeline.register_batch(batch, anchor_ids)
            last_id, correction, discarded_ids = pipeline.commit_batch(batch, predictions)
            if correction is not None:
                pipeline.apply_correction(*correction)
                if discarded_ids:
                    preloaded = None
                elif preloaded is not None:
                    preloaded = (preloaded[0], preloaded[1], None)
            frame_id = last_id + 1
        pipeline.report_progress(len(pipeline.frames) - 1)
        pipeline.refine_nonkeyframes()
    pipeline.finish()


class _Pipeline:
    def __init__(self, args, reader):
        self.args = args
        self.reader = reader

    def initialize_runtime(self):
        torch.set_num_threads(4)
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.initial_ids = (0, 1)
        if not self.reader.has_frame(self.initial_ids[-1]):
            raise ValueError("Initial frames require at least two input frames")
        self.args.resolution = self.reader.resolution
        if self.args.replay_fps is None:
            self.args.replay_fps = self.reader.fps
        print(
            f"Selected input resolution: "
            f"{self.args.resolution[0]}x{self.args.resolution[1]}",
            flush=True,
        )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch."
            )
        self.device = torch.device(self.args.device)
        index = self.device.index
        if index is None:
            index = torch.cuda.current_device()
        count = torch.cuda.device_count()
        if index >= count:
            raise ValueError(
                f"CUDA device index {index} is out of range; found {count} GPU(s)."
            )
        self.device = torch.device("cuda", index)
        torch.cuda.set_device(self.device)
        hardware = torch.cuda.get_device_properties(self.device)
        dtype = inference_dtype(self.device)
        precision = "BF16" if dtype == torch.bfloat16 else "FP16"
        print(
            f"GPU: {hardware.name} | VRAM: {hardware.total_memory / 1024**3:.1f} GiB | "
            f"AMP: {precision}",
            flush=True,
        )
        if dtype == torch.float16:
            print("Native BF16 is unavailable; using FP16.", flush=True)
        self.output = Path(self.args.output)
        self.output.mkdir(parents=True, exist_ok=False)
        if self.args.save_frames:
            (self.output / "frames").mkdir()
        self.model, model_meta = load_model(self.args, self.device)
        self.salad = SaladRetriever(
            self.args.salad_checkpoint,
            self.args.salad_resolution,
            self.device,
            use_amp=getattr(self.args, "salad_amp", False),
        )
        self.config = dict(
            vars(self.args),
            pipeline="memory",
            model=model_meta,
            input_source=self.reader.source.info,
            frame_names=self.reader.names,
            timestamps=self.reader.timestamps,
        )
        self.config["direct_scene_temporal_fill"] = True
        (self.output / "config.json").write_text(json.dumps(self.config, indent=2) + "\n")
        self.recorder = None
        if self.args.save_replay:
            from slam3r.replay.recorder import ReplayRecorder

            self.recorder = ReplayRecorder(
                self.output, self.args.resolution, self.args.replay_fps, self.args.model
            )
        torch.cuda.reset_peak_memory_stats(self.device)
        self.start = time.perf_counter()
        self.frames, self.keyframes, self.image_cache = ({}, {}, self.reader.cache)
        self.retrieval_buffer = RetrievalBuffer(self.args.buffer_size)
        self.nonkeyframe_tokens = {}
        self._token_cache_bytes = 0
        self._token_cache_limit = int(
            max(0.0, float(getattr(self.args, "token_cache_gb", 4.0))) * (1024**3)
        )
        self.timing = dict(
            init=0.0,
            retrieval=0.0,
            overlap=0.0,
            scene_prepare=0.0,
            register=0.0,
            loop_retrieval=0.0,
            loop_verify=0.0,
            loop_g2c=0.0,
            loop_refill=0.0,
        )
        self.loop_corrections, self.loop_refine_nonkeyframes_frames = (0, 0)
        self.bootstrap_g2c_corrections = 0
        self.last_loop_correction_keyframe_count = None
        self.deferred_refine_nonkeyframes_intervals = []
        (
            self.cached_anchor_ids,
            self.cached_reference_id,
            self.cached_anchor_conditions,
        ) = (None, None, None)
        self.previous_retrieved_ids, self.previous_keyframe_added = (None, False)
        self.previous_buffer_anchor_ids = ()
        self.previous_latest_keyframe_id, self.anchor_reuse_age = (None, 0)
        self.salad_first_scores = {}
        self.focal_sum = torch.zeros(2, dtype=torch.float64)
        self.focal_count = 0

    def _cache_nonkeyframe_token(self, frame_id, token):
        if token is None or not isinstance(token, torch.Tensor):
            return
        cache = getattr(self, "nonkeyframe_tokens", None)
        limit = getattr(self, "_token_cache_limit", 0)
        if cache is None or limit <= 0 or frame_id in cache:
            return
        nbytes = token.numel() * token.element_size()
        if self._token_cache_bytes + nbytes <= limit:
            cache[frame_id] = token.detach().cpu().contiguous()
            self._token_cache_bytes += nbytes

    def initialize_reconstruction(self):
        initial_reference_index = 0
        initial_reference = self.initial_ids[0]
        images = [self.reader.image(i) for i in self.initial_ids]
        images_u8 = [self.image_cache[i] for i in self.initial_ids]
        started = time.perf_counter()
        initial, i2p_seconds = predict_i2p(
            self.model, images, self.device, reference_id=initial_reference_index
        )
        if isinstance(self.model, nn.Module) and hasattr(
            self.model, "finalize_for_tracking"
        ):
            self.model.finalize_for_tracking(
                compile_mode=getattr(self.args, "compile", "none")
            )
        local = transform_frames(
            initial, torch.linalg.inv(initial[initial_reference_index]["c2w"]), 1.0
        )
        init_masks = anchor_masks(local, self.args.anchor_conf_threshold)
        init_scale = geometry_scale(
            [dict(frame, valid_mask=mask) for frame, mask in zip(local, init_masks)]
        )
        normalized = transform_frames(local, torch.eye(4), 1.0 / init_scale)
        normalized[initial_reference_index]["c2w"] = torch.eye(4)
        tokens = encode_tokens_batch_uint8(self.model, images_u8, self.device)
        for frame_id, image, token, frame in zip(
            self.initial_ids, images, tokens, normalized
        ):
            self.frames[frame_id] = frame
            self.record_focal(frame)
            if frame_id > 0:
                previous_keyframe_id = max(self.keyframes)
                motion = keyframe_pose_motion(self.keyframes[previous_keyframe_id], frame)
                add = (
                    motion[0] >= self.args.keyframe_add_relative_translation_threshold
                    or motion[1] >= self.args.keyframe_add_rotation_threshold_deg
                )
            else:
                add = True
            if add:
                if image is None and hasattr(self.reader, "image"):
                    image = self.reader.image(frame_id)
                add_keyframe(self.keyframes, frame_id, image, token, frame, self.device)
                self.retrieval_buffer.add(frame_id)
            else:
                self._cache_nonkeyframe_token(frame_id, token)
        self.timing["init"] = time.perf_counter() - started
        if self.recorder is not None:
            for initial_id in self.initial_ids:
                self.recorder.commit(
                    initial_id,
                    self.image_cache[initial_id],
                    self.frames[initial_id],
                    initial_id in self.keyframes,
                    name=self.reader.names[initial_id],
                    timestamp=self.reader.timestamps[initial_id],
                )
        self.log(
            self.events,
            dict(
                mode="initialized",
                frames=len(self.initial_ids),
                keyframe_ids=sorted(self.keyframes),
                reference=initial_reference,
                seconds=i2p_seconds,
            ),
        )
        if len(self.keyframes) >= self.args.bootstrap_keyframe_count:
            keyframe_ids = sorted(self.keyframes)[: self.args.bootstrap_keyframe_count]
            bootstrap_reference = keyframe_ids[
                0 if len(keyframe_ids) == 2 else len(keyframe_ids) // 2
            ]
            correction, focal_delta = apply_loop_correction(
                self.model,
                self.keyframes,
                self.frames,
                bootstrap_reference,
                keyframe_ids[-1],
                self.args,
                self.device,
                first_id=keyframe_ids[0],
            )
            if self.recorder is not None:
                self.recorder.correction(
                    "bootstrap", self.model, self.keyframes, self.frames,
                    self.image_cache, correction, self.args, self.device,
                )
            self.deferred_refine_nonkeyframes_intervals.append(
                correction["pending_nonmemory_interval"]
            )
            self.focal_sum.add_(focal_delta)
            self.timing["loop_g2c"] += correction["g2c_total_seconds"]
            self.bootstrap_g2c_corrections += 1
            self.log(
                self.events,
                dict(
                    mode="bootstrap_g2c",
                    frame_id=correction["current_id"],
                    first_keyframe=correction["memory_ids"][0],
                    keyframes=correction["memory_count"],
                    seconds=correction["g2c_total_seconds"],
                ),
            )
            self.report_correction("bootstrap", correction)

    def _fast_tracking(self):
        return (
            isinstance(self.model, nn.Module)
            and getattr(self.model, "_tracking_finalized", False) is True
        )

    def _preencode_salad_window(self, start_id):
        if (
            self.args.max_register_batch <= 1
            or not hasattr(self.salad, "encode_batch")
            or not hasattr(self.salad, "descriptors")
            or start_id in self.salad.descriptors
        ):
            return
        ids = []
        for offset in range(self.args.max_register_batch):
            fid = start_id + offset
            if not self.reader.has_frame(fid):
                break
            if fid not in self.salad.descriptors:
                ids.append(fid)
        if not ids:
            return
        salad_cache = getattr(self.reader, "salad_cache", None)
        chws = [
            salad_cache.pop(fid, None) if salad_cache is not None else None
            for fid in ids
        ]
        imgs = [
            None if chw is not None else self.reader.image(fid)
            for fid, chw in zip(ids, chws)
        ]
        self.salad.encode_batch(ids, images=imgs, salad_chws=chws)

    def select_anchors(self, frame_id, preloaded):
        if preloaded is None:
            if self._fast_tracking():
                self.reader.has_frame(frame_id)
                image = None
            else:
                image = self.reader.image(frame_id)
            token = None
            preloaded_scores = None
        else:
            image, token, preloaded_scores = preloaded
            preloaded = None
        latest_keyframe_id = max(self.keyframes)
        anchor_reused, soft_updated, anchor_error_ratio = (False, False, None)
        started = time.perf_counter()
        direct_overlap_seconds = 0.0
        scores = {} if preloaded_scores is None else dict(preloaded_scores)
        cached_query_geometry = None
        cached_overlaps = {}
        if (
            self.cached_anchor_ids is not None
            and self.anchor_reuse_age < self.args.anchor_reuse_max_age
            and self.retrieval_buffer.contains_all(self.previous_buffer_anchor_ids)
        ):
            score_ids = [
                i for i in self.previous_retrieved_ids if i != latest_keyframe_id
            ]
            validation_ids = (
                [i for i in score_ids if i != self.previous_latest_keyframe_id]
                if self.previous_keyframe_added
                else score_ids
            )
            missing_previous = {
                i: self.keyframes[i] for i in score_ids if i not in scores
            }
            if missing_previous:
                scores.update(self.score_candidates(missing_previous, frame_id, image))
            if validation_ids:
                anchor_error_ratio = salad_anchor_similarity_ratio(
                    self.salad_first_scores, scores, validation_ids
                )
            reuse_allowed = (
                not validation_ids or anchor_error_ratio >= self.args.salad_reuse_ratio
            )
            if reuse_allowed:
                soft_updated = self.previous_keyframe_added
                anchor_reused = not soft_updated
        if anchor_reused or soft_updated:
            retrieved_ids = list(self.previous_retrieved_ids)
            self.anchor_reuse_age += 1
        else:
            overlap_started = time.perf_counter()
            cached_query_geometry = overlap_reference(
                self.frames[frame_id - 1], self.device
            )
            eligible_ids, cached_overlaps = direct_overlap_candidates_with_scores(
                self.retrieval_buffer.entries(self.keyframes),
                cached_query_geometry,
                self.device,
                self.args.group_query_depth_relative,
                self.args.group_query_overlap_min,
            )
            direct_overlap_seconds = time.perf_counter() - overlap_started
            self.timing["overlap"] += direct_overlap_seconds
            remaining = {i: self.keyframes[i] for i in eligible_ids if i not in scores}
            if remaining:
                scores.update(self.score_candidates(remaining, frame_id, image))
        self.timing["retrieval"] += time.perf_counter() - started - direct_overlap_seconds
        if not (anchor_reused or soft_updated):
            started = time.perf_counter()
            retrieved_ids, selected_from_overlap = select_direct_anchor(
                scores, eligible_ids, self.args.num_anchors, frame_id, self.keyframes
            )
            missing_anchor = {
                i: self.keyframes[i] for i in retrieved_ids if i not in scores
            }
            if missing_anchor:
                retrieval_started = time.perf_counter()
                scores.update(self.score_candidates(missing_anchor, frame_id, image))
                self.timing["retrieval"] += time.perf_counter() - retrieval_started
            self.timing["overlap"] += time.perf_counter() - started
            self.previous_retrieved_ids = list(retrieved_ids)
            self.previous_buffer_anchor_ids = tuple(selected_from_overlap)
            self.salad_first_scores = {
                i: scores[i]["salad_similarity"] for i in retrieved_ids
            }
            self.anchor_reuse_age = 0
        anchor_ids = sorted(set(retrieved_ids) | {latest_keyframe_id})
        reference_held = anchor_reused
        reference_id = self.cached_reference_id if reference_held else min(anchor_ids)
        reference_candidate_overlaps = None
        if not reference_held:
            overlap_started = time.perf_counter()
            query_geometry = (
                cached_query_geometry
                if cached_query_geometry is not None
                else overlap_reference(self.frames[frame_id - 1], self.device)
            )
            reference_candidate_overlaps = {}
            for index in anchor_ids:
                if index in cached_overlaps:
                    reference_candidate_overlaps[index] = cached_overlaps[index]
                else:
                    reference_candidate_overlaps[index] = query_overlap(
                        self.keyframes[index],
                        query_geometry,
                        self.device,
                        self.args.group_query_depth_relative,
                    )["overlap"]
            eligible = [
                index
                for index in anchor_ids
                if reference_candidate_overlaps[index]
                >= self.args.reference_query_overlap_min
            ]
            reference_id = (
                min(eligible)
                if eligible
                else max(
                    anchor_ids,
                    key=lambda index: (reference_candidate_overlaps[index], index),
                )
            )
            self.timing["overlap"] += time.perf_counter() - overlap_started
        batch = [
            dict(
                frame_id=frame_id,
                image=image,
                token=token,
                scores=scores,
                anchor_candidate_overlaps=reference_candidate_overlaps,
            )
        ]
        return (anchor_ids, reference_id, batch)

    def prepare_anchors(self, anchor_ids, reference_id):
        anchor_key = tuple(anchor_ids)
        reference_index = anchor_ids.index(reference_id)
        started = time.perf_counter()
        anchor_cache_hit = (
            anchor_key == self.cached_anchor_ids
            and reference_id == self.cached_reference_id
        )
        if not anchor_cache_hit:
            entries = [self.keyframes[i] for i in anchor_ids]
            views, reference, scale = build_anchor_views(
                entries, self.args.anchor_conf_threshold, reference_index=reference_index
            )
            anchor_views = upload_anchor_views(views, entries, self.device)
            anchor_kv = self.model.prepare_anchor(anchor_views, reference_index)
            self.cached_anchor_conditions = (anchor_kv, reference, scale)
            self.cached_anchor_ids = anchor_key
            self.cached_reference_id = reference_id
        self.timing["scene_prepare"] += time.perf_counter() - started

    def collect_batch(self, batch):
        preloaded = None
        latest_keyframe_id = max(self.keyframes)
        last_batch_id = batch[0]["frame_id"]
        max_more = min(
            self.args.max_register_batch - len(batch),
            self.args.anchor_reuse_max_age - self.anchor_reuse_age,
        )
        if max_more <= 0:
            return None

        lookahead_ids = []
        for step in range(1, max_more + 1):
            candidate_id = last_batch_id + step
            if not self.reader.has_frame(candidate_id):
                break
            lookahead_ids.append(candidate_id)
        if not lookahead_ids:
            return None

        fast_tracking = self._fast_tracking()
        lookahead_images = (
            [None] * len(lookahead_ids)
            if fast_tracking
            else [self.reader.image(fid) for fid in lookahead_ids]
        )
        score_ids = [
            i for i in self.previous_retrieved_ids if i != latest_keyframe_id
        ]
        started = time.perf_counter()
        if score_ids:
            salad_cache = getattr(self.reader, "salad_cache", None)
            salad_chws = (
                [salad_cache.pop(fid, None) for fid in lookahead_ids]
                if salad_cache is not None
                else None
            )
            descriptors = getattr(self.salad, "descriptors", ())
            if fast_tracking:
                score_images = [
                    None
                    if (
                        fid in descriptors
                        or (salad_chws is not None and salad_chws[idx] is not None)
                    )
                    else self.reader.image(fid)
                    for idx, fid in enumerate(lookahead_ids)
                ]
            else:
                score_images = lookahead_images
            scores_list = self.salad.score_keyframes_batch(
                {i: self.keyframes[i] for i in score_ids},
                lookahead_ids,
                score_images,
                salad_chws=salad_chws,
            )
        else:
            scores_list = [{} for _ in lookahead_ids]
        self.timing["retrieval"] += time.perf_counter() - started

        for next_id, next_image, next_scores in zip(
            lookahead_ids, lookahead_images, scores_list
        ):
            if score_ids:
                ratio = salad_anchor_similarity_ratio(
                    self.salad_first_scores, next_scores, score_ids
                )
            else:
                ratio = 1.0
            if ratio < self.args.salad_reuse_ratio:
                preloaded = (next_image, None, next_scores)
                break
            batch.append(
                dict(
                    frame_id=next_id,
                    image=next_image,
                    token=None,
                    scores=next_scores,
                    anchor_candidate_overlaps=None,
                )
            )
            self.anchor_reuse_age += 1
        return preloaded

    def _ensure_batch_tokens(self, batch):
        missing = [row for row in batch if row["token"] is None]
        if not missing:
            return
        images_u8 = [self.image_cache[row["frame_id"]] for row in missing]
        tokens = encode_tokens_batch_uint8(self.model, images_u8, self.device)
        for row, tok in zip(missing, tokens):
            row["token"] = tok

    def register_batch(self, batch, anchor_ids):
        self._ensure_batch_tokens(batch)
        anchor_kv, reference, scale = self.cached_anchor_conditions
        reference_id = self.cached_reference_id
        image, token = (batch[0]["image"], batch[0]["token"])
        started = time.perf_counter()
        if self.args.max_register_batch == 1:
            batch_frames = [
                register_one_cached(
                    self.model, anchor_kv, image, token, reference, scale, self.device
                )
            ]
        else:
            batch_frames = register_batch_cached(
                self.model,
                anchor_kv,
                [row["image"] for row in batch],
                [row["token"] for row in batch],
                reference,
                scale,
                self.device,
            )
        self.timing["register"] += time.perf_counter() - started
        previous = self.frames[batch[0]["frame_id"] - 1]
        original_ratio = batch_start_motion_ratio(batch_frames[0], previous)
        if original_ratio > self.args.batch_start_motion_max_scales:
            original_reference_id = reference_id
            overlaps = batch[0]["anchor_candidate_overlaps"]
            if overlaps is None:
                overlap_started = time.perf_counter()
                query_geometry = overlap_reference(previous, self.device)
                overlaps = {}
                for index in anchor_ids:
                    overlaps[index] = query_overlap(
                        self.keyframes[index],
                        query_geometry,
                        self.device,
                        self.args.group_query_depth_relative,
                    )["overlap"]
                self.timing["overlap"] += time.perf_counter() - overlap_started
            ranked_references = sorted(
                (index for index in anchor_ids if index != original_reference_id),
                key=lambda index: (-overlaps[index], -index),
            )
            attempt_count = 0
            accepted = False
            entries = [self.keyframes[index] for index in anchor_ids]
            for candidate_id in ranked_references:
                retry_index = anchor_ids.index(candidate_id)
                retry_started = time.perf_counter()
                retry_views, retry_reference, retry_scale = build_anchor_views(
                    entries, self.args.anchor_conf_threshold, reference_index=retry_index
                )
                retry_gpu = upload_anchor_views(retry_views, entries, self.device)
                retry_kv = self.model.prepare_anchor(retry_gpu, retry_index)
                self.timing["scene_prepare"] += time.perf_counter() - retry_started
                retry_started = time.perf_counter()
                if self.args.max_register_batch == 1:
                    retry_frames = [
                        register_one_cached(
                            self.model, retry_kv, image, token, retry_reference,
                            retry_scale, self.device,
                        )
                    ]
                else:
                    retry_frames = register_batch_cached(
                        self.model,
                        retry_kv,
                        [row["image"] for row in batch],
                        [row["token"] for row in batch],
                        retry_reference,
                        retry_scale,
                        self.device,
                    )
                self.timing["register"] += time.perf_counter() - retry_started
                ratio = batch_start_motion_ratio(retry_frames[0], previous)
                attempt_count += 1
                if ratio <= self.args.batch_start_motion_max_scales:
                    batch_frames, anchor_kv = (retry_frames, retry_kv)
                    reference, scale = (retry_reference, retry_scale)
                    reference_id = candidate_id
                    self.cached_reference_id = candidate_id
                    self.cached_anchor_conditions = (anchor_kv, reference, scale)
                    batch[0]["anchor_candidate_overlaps"] = overlaps
                    accepted = True
                    break
            self.log(
                self.events,
                dict(
                    mode="reference_retry",
                    frame_id=batch[0]["frame_id"],
                    attempts=attempt_count,
                    reference=reference_id,
                    resolved=accepted,
                ),
            )
        return batch_frames

    def commit_batch(self, batch, batch_frames):
        latest_keyframe_id = max(self.keyframes)
        pending_loop = None
        batch_added_ids = []
        pose_decisions = batch_pose_keyframe_decisions(
            self.keyframes[latest_keyframe_id],
            batch_frames,
            self.args.keyframe_add_relative_translation_threshold,
            self.args.keyframe_add_rotation_threshold_deg,
        )
        salad_cache = getattr(self.reader, "salad_cache", None)
        last_committed_id = None
        for batch_index, (row, frame) in enumerate(zip(batch, batch_frames)):
            frame_id, image, token = (row["frame_id"], row["image"], row["token"])
            if salad_cache is not None:
                salad_cache.pop(frame_id, None)
            scores = row["scores"]
            self.frames[frame_id] = frame
            self.record_focal(frame)
            add = pose_decisions[batch_index]
            evicted_id = None
            if add:
                if image is None and hasattr(self.reader, "image"):
                    image = self.reader.image(frame_id)
                add_keyframe(self.keyframes, frame_id, image, token, frame, self.device)
                evicted_id = self.retrieval_buffer.add(frame_id)
                batch_added_ids.append(frame_id)
                if len(self.keyframes) == self.args.bootstrap_keyframe_count:
                    keyframe_ids = sorted(self.keyframes)
                    bootstrap_reference = keyframe_ids[
                        0 if len(keyframe_ids) == 2 else len(keyframe_ids) // 2
                    ]
                    pending_loop = (
                        bootstrap_reference,
                        frame_id,
                        keyframe_ids[0],
                        "bootstrap",
                    )
                cooled = not loop_correction_ready(
                    len(self.keyframes),
                    self.last_loop_correction_keyframe_count,
                    self.args.loop_cooldown_keyframe,
                )
                if (not cooled) and (pending_loop is None):
                    accepted_id, retrieval_seconds, verify_seconds = detect_loop(
                        self.model, self.keyframes, self.retrieval_buffer.ids, frame_id,
                        image, token, scores, self.args, self.device,
                        score_fn=self.score_candidates,
                    )
                    self.timing["loop_retrieval"] += retrieval_seconds
                    self.timing["loop_verify"] += verify_seconds
                    if accepted_id is not None:
                        pending_loop = (accepted_id, frame_id, accepted_id, "loop")
            else:
                self._cache_nonkeyframe_token(frame_id, token)
            if self.recorder is not None:
                self.recorder.commit(
                    frame_id,
                    self.image_cache[frame_id],
                    frame,
                    add,
                    name=self.reader.names[frame_id],
                    timestamp=self.reader.timestamps[frame_id],
                )
            self.previous_latest_keyframe_id = latest_keyframe_id
            self.previous_keyframe_added = bool(batch_added_ids)
            if add:
                self.log(
                    self.events,
                    dict(
                        mode="keyframe_added",
                        frame_id=frame_id,
                        keyframes=len(self.keyframes),
                        buffer_frames=len(self.retrieval_buffer),
                        retained=frame_id in self.retrieval_buffer,
                        evicted_id=evicted_id,
                    ),
                )
            if add and len(self.keyframes) % 5 == 0:
                self.report_progress(frame_id)
            last_committed_id = frame_id
            if pending_loop is not None:
                break
        discarded_ids = [
            row["frame_id"] for row in batch if row["frame_id"] > last_committed_id
        ]
        if discarded_ids:
            self.log(
                self.events,
                dict(
                    mode="batch_discarded",
                    frame_id=last_committed_id,
                    frames=len(discarded_ids),
                ),
            )
        return (last_committed_id, pending_loop, discarded_ids)

    def apply_correction(self, old_id, loop_end_id, first_id, correction_kind):
        (
            self.cached_anchor_ids,
            self.cached_reference_id,
            self.cached_anchor_conditions,
        ) = (None, None, None)
        torch.cuda.empty_cache()
        correction, focal_delta = apply_loop_correction(
            self.model, self.keyframes, self.frames, old_id, loop_end_id,
            self.args, self.device,
            first_id=first_id,
        )
        if self.recorder is not None:
            self.recorder.correction(
                correction_kind, self.model, self.keyframes, self.frames,
                self.image_cache, correction, self.args, self.device,
            )
        self.deferred_refine_nonkeyframes_intervals.append(
            correction["pending_nonmemory_interval"]
        )
        self.focal_sum.add_(focal_delta)
        self.timing["loop_g2c"] += correction["g2c_total_seconds"]
        self.bootstrap_g2c_corrections += correction_kind == "bootstrap"
        self.loop_corrections += correction_kind == "loop"
        if correction_kind == "loop":
            self.last_loop_correction_keyframe_count = len(self.keyframes)
        self.previous_retrieved_ids = None
        self.previous_latest_keyframe_id = None
        self.salad_first_scores = {}
        self.previous_keyframe_added, self.anchor_reuse_age = (False, 0)
        for changed_id in correction["updated_frame_ids"]:
            if self.args.save_frames:
                save_frame(self.output / "frames", changed_id, self.frames[changed_id])
        self.log(
            self.events,
            dict(
                mode="bootstrap_g2c"
                if correction_kind == "bootstrap"
                else "loop_correction",
                frame_id=loop_end_id,
                first_keyframe=correction["memory_ids"][0],
                keyframes=correction["memory_count"],
                seconds=correction["g2c_total_seconds"],
            ),
        )
        self.report_correction(correction_kind, correction)

    def refine_nonkeyframes(self):
        if self.deferred_refine_nonkeyframes_intervals:
            dirty = deferred_nonkeyframe_ids(
                self.keyframes, self.deferred_refine_nonkeyframes_intervals
            )
            (
                self.cached_anchor_ids,
                self.cached_reference_id,
                self.cached_anchor_conditions,
            ) = (None, None, None)
            torch.cuda.empty_cache()
            started = time.perf_counter()
            token_cache = getattr(self, "nonkeyframe_tokens", None)
            with tqdm(
                total=len(dirty), desc="Refining non-keyframes", unit="frame",
                dynamic_ncols=True, disable=not dirty,
            ) as progress:
                updated, _ = refine_nonkeyframes(
                    self.model,
                    self.keyframes,
                    self.image_cache,
                    sorted(self.keyframes),
                    self.args.anchor_conf_threshold,
                    self.args.nonkeyframe_batch_size,
                    self.device,
                    query_filter=dirty,
                    progress=progress,
                    token_cache=token_cache,
                )
            repair_nonkeyframe_spikes(
                self.model,
                self.keyframes,
                self.frames,
                updated,
                self.image_cache,
                sorted(self.keyframes),
                self.args.anchor_conf_threshold,
                self.args.nonkeyframe_batch_size,
                self.args.nonkeyframe_spike_factor,
                self.device,
                token_cache=token_cache,
            )
            if token_cache is not None:
                token_cache.clear()
            if set(updated) != dirty:
                raise RuntimeError(
                    "Deferred loop refill did not cover every affected non-memory frame"
                )
            for changed_id, corrected_frame in updated.items():
                previous = self.frames[changed_id]
                self.focal_sum.add_(
                    corrected_frame["intrinsics"][[0, 1], [0, 1]].double()
                    - previous["intrinsics"][[0, 1], [0, 1]].double()
                )
                self.frames[changed_id] = corrected_frame
                if self.args.save_frames:
                    save_frame(self.output / "frames", changed_id, corrected_frame)
            seconds = time.perf_counter() - started
            self.timing["loop_refill"] += seconds
            self.loop_refine_nonkeyframes_frames += len(updated)
            self.log(
                self.events,
                dict(mode="nonkeyframes_refined", frames=len(updated), seconds=seconds),
            )

    def finish(self):
        frame_count = len(self.frames)
        self.config["input_source"] = self.reader.source.info
        self.config["keyframe_ids"] = sorted(self.keyframes)
        self.config["retrieval_buffer_ids"] = list(self.retrieval_buffer.ids)
        (self.output / "config.json").write_text(json.dumps(self.config, indent=2) + "\n")
        if self.recorder is not None:
            self.recorder.finish(self.frames)
        replay_seconds = self.recorder.seconds if self.recorder is not None else 0.0
        inference_wall_seconds = time.perf_counter() - self.start
        summary = dict(
            frames=frame_count,
            initial_frames=len(self.initial_ids),
            memory_frames=len(self.keyframes),
            retrieval_buffer_frames=len(self.retrieval_buffer),
            retrieval_buffer_evictions=self.retrieval_buffer.evictions,
            retrieval_buffer_rejections=self.retrieval_buffer.rejections,
            loop_corrections=self.loop_corrections,
            bootstrap_g2c_corrections=self.bootstrap_g2c_corrections,
            loop_refill_frames=self.loop_refine_nonkeyframes_frames,
            predicted_focal_mean_px=(self.focal_sum / self.focal_count).tolist(),
            **{key + "_seconds": value for key, value in self.timing.items()},
            inference_seconds=inference_wall_seconds - replay_seconds,
            inference_wall_seconds=inference_wall_seconds,
            replay_seconds=replay_seconds,
            peak_allocated_gb=torch.cuda.max_memory_allocated(self.device) / 2**30,
        )
        export_results(
            self.output, frame_count, self.frames, self.image_cache, self.args, summary
        )
        terminal_summary = dict(
            frames=summary["frames"],
            keyframes=summary["memory_frames"],
            points=summary["points"],
            inference_seconds=round(summary["inference_seconds"], 2),
            total_wall_seconds=round(summary["total_wall_seconds"], 2),
            peak_allocated_gb=round(summary["peak_allocated_gb"], 2),
        )
        print(json.dumps(terminal_summary, indent=2), flush=True)
        print(f"Details: {self.output / 'summary.json'}", flush=True)

    def score_candidates(self, candidates, query_id, query_image):
        self._preencode_salad_window(query_id)
        salad_cache = getattr(self.reader, "salad_cache", None)
        salad_chw = salad_cache.pop(query_id, None) if salad_cache is not None else None
        if (
            query_image is None
            and salad_chw is None
            and query_id not in getattr(self.salad, "descriptors", ())
        ):
            query_image = self.reader.image(query_id)
        return self.salad.score_keyframe(
            candidates, query_id, query_image, salad_chw=salad_chw
        )

    def report_progress(self, frame_id):
        elapsed = max(time.perf_counter() - self.start, 1e-6)
        minutes, seconds = divmod(int(elapsed), 60)
        hours, minutes = divmod(minutes, 60)
        total = self.reader.frame_count
        print(
            f"{frame_id + 1}/{total if total is not None else '?'} frames | "
            f"{len(self.keyframes)} keyframes | "
            f"elapsed {hours:02d}:{minutes:02d}:{seconds:02d} | "
            f"avg {(frame_id + 1) / elapsed:.1f} FPS",
            flush=True,
        )

    def report_correction(self, kind, correction):
        first, last = correction["pending_nonmemory_interval"]
        keyframes = correction["memory_count"]
        nonkeyframes = last - first + 1 - keyframes
        print(
            f"{kind} G2C {first}->{last}: "
            f"{keyframes} keyframes, {nonkeyframes} non-keyframes",
            flush=True,
        )

    def record_focal(self, frame):
        focal = frame["intrinsics"][[0, 1], [0, 1]].double()
        self.focal_sum.add_(focal)
        self.focal_count += 1

    def log(self, stream, record):
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
