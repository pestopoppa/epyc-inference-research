"""CPU reference layouts and telemetry for Colab training.

Masks use True for allowed attention. Label-shift masks index the predicting
token, so a sequence's final token is always False. Restore indices map
logical token order to physical offsets. Trainers supply the THD forward
implementation appropriate for their model and attention backend.
"""
from array import array
import heapq
import math
from operator import index

TELEMETRY_KEY = "colab_training_metrics"
SCHEMA_VERSION = 1


def _aligned(length, alignment):
    return ((length + alignment - 1) // alignment) * alignment


def pack_flat_sequences(sequences, alignment=1, tail_pad_to=None):
    """Pack aligned segments. An absolute tail bucket sits outside both offset arrays."""
    alignment = index(alignment)
    if alignment < 1:
        raise ValueError("alignment must be positive")
    logical, physical = array("i", [0]), array("i", [0])
    tokens, positions, samples, valid, shift, restore = [], [], [], [], [], []

    def pad(count):
        tokens.extend([0] * count)
        positions.extend([0] * count)
        samples.extend([-1] * count)
        valid.extend([False] * count)
        shift.extend([False] * count)

    for sample, seq in enumerate(sequences):
        seq = [index(token) for token in (seq.tolist() if hasattr(seq, "tolist") else seq)]
        length = len(seq)
        restore.extend(range(len(tokens), len(tokens) + length))
        tokens.extend(seq)
        positions.extend(range(length))
        samples.extend([sample] * length)
        valid.extend([True] * length)
        if length:
            shift.extend([True] * (length - 1) + [False])
        pad(_aligned(length, alignment) - length)
        logical.append(logical[-1] + length)
        physical.append(len(tokens))
    if tail_pad_to is not None:
        tail_pad_to = index(tail_pad_to)
        if tail_pad_to < len(tokens):
            raise ValueError("tail bucket must fit the physical segments")
        pad(tail_pad_to - len(tokens))
    return dict(input_ids=tokens, logical_cu_seqlens=logical, physical_cu_seqlens=physical,
                position_ids=positions, sample_ids=samples, valid_mask=valid,
                label_shift_mask=shift, restore_indices=restore)


def build_block_diagonal_causal_mask(logical_cu_seqlens, total_len):
    """Build the dense reference mask in logical coordinates, including masked tail."""
    offsets = [index(x) for x in logical_cu_seqlens]
    total_len = index(total_len)
    if (not offsets or offsets[0] != 0 or offsets[-1] > total_len
            or any(a > b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError("invalid cumulative lengths")
    mask = [[False] * total_len for _ in range(total_len)]
    for start, end in zip(offsets, offsets[1:]):
        for row in range(start, end):
            mask[row][start:row + 1] = [True] * (row - start + 1)
    return mask


def pack_grpo_prefix_tree(shared_prefix, branches):
    """Pack suffixes behind a shared prefix and map each original branch to storage.

    Multiplicity applies to per-occurrence prefix losses. Autograd through the
    shared representation already sums gradient contributions from all suffixes.
    """
    prefix = list(shared_prefix)
    branches = [list(branch) for branch in branches]
    if not branches:
        raise ValueError("at least one branch is required")
    depth = len(prefix)
    packed = pack_flat_sequences([prefix, *branches])
    offsets = packed["logical_cu_seqlens"]
    tokens = packed["input_ids"]
    mask = build_block_diagonal_causal_mask(offsets, len(tokens))
    for row in mask[depth:]:
        row[:depth] = [True] * depth
    repeated = depth * len(branches) + sum(map(len, branches))
    savings = (repeated - len(tokens)) / repeated if repeated else 0.0
    return dict(input_ids=tokens, position_ids=list(range(depth)) + [
                    d for branch in branches for d in range(depth, depth + len(branch))],
                ancestor_mask=mask, multiplicity_weights=[len(branches)] * depth +
                [1] * (len(tokens) - depth), branch_restore_indices=[
                    list(range(depth)) + list(range(a, b)) for a, b in zip(offsets[1:], offsets[2:])],
                prefix_savings_ratio=savings, recommended_layout="tree" if savings >= 0.30 else "flat")


def karmarkar_karp_dynamic_batch(lengths, max_tokens, quad_weight=1e-4, alignment=1):
    """Multiway largest differencing, pairing heaviest and lightest partial bins."""
    lengths = [index(length) for length in lengths]
    max_tokens, alignment = index(max_tokens), index(alignment)
    if (max_tokens < 1 or alignment < 1 or any(length < 0 for length in lengths)
            or not math.isfinite(quad_weight) or quad_weight < 0):
        raise ValueError("invalid batching parameters")
    sizes = [_aligned(length, alignment) for length in lengths]
    if any(size > max_tokens for size in sizes):
        raise ValueError("individual aligned sample exceeds max_tokens")
    if not sizes:
        return []
    first = max(1, (sum(sizes) + max_tokens - 1) // max_tokens)
    for count in range(first, len(sizes) + 1):
        # Sparse partial partitions avoid materializing empty bins in the heap.
        heap = [(-(length + quad_weight * length ** 2), i,
                 [(length + quad_weight * length ** 2, [i])])
                for i, length in enumerate(sizes)]
        heapq.heapify(heap)
        serial = len(sizes)
        while len(heap) > 1:
            _, _, left = heapq.heappop(heap)
            _, _, right = heapq.heappop(heap)
            unpaired = min(len(right), count - len(left))
            merged = left.copy()
            for offset, (work, members) in enumerate(right[unpaired:], 1):
                pos = len(left) - offset
                other_work, other_members = left[pos]
                merged[pos] = (work + other_work, other_members + members)
            merged.extend(right[:unpaired])
            merged.sort(key=lambda item: item[0], reverse=True)
            spread = merged[0][0] - (merged[-1][0] if len(merged) == count else 0)
            heapq.heappush(heap, (-spread, serial, merged))
            serial += 1
        bins = [members for _, members in heap[0][2]]
        if all(sum(sizes[i] for i in batch) <= max_tokens for batch in bins):
            return bins
    raise AssertionError("one bin per sample must fit")


def compute_token_mean_loss(per_token_losses, valid_masks, microbatch_denominators=None):
    """Sum selected losses over the accumulation window's supervised token count.

    Pass all microbatch token counts when evaluating just one microbatch before
    backward. A torch mask selects tensors without detaching their gradients.
    """
    counts, sums = [], []
    for losses, mask in zip(per_token_losses, valid_masks, strict=True):
        if hasattr(losses, "detach"):
            import torch

            mask = torch.as_tensor(mask, dtype=torch.bool, device=losses.device)
            selected = losses[mask]
            counts.append(selected.numel())
            sums.append(selected.sum(dtype=torch.float32) if selected.dtype in
                        (torch.float16, torch.bfloat16) else selected.sum())
        else:
            selected = [loss for loss, keep in zip(losses, mask, strict=True) if keep]
            counts.append(len(selected))
            sums.append(math.fsum(selected))
    observed = sum(counts)
    if microbatch_denominators is None:
        denominator = observed
    else:
        denominators = [index(count) for count in microbatch_denominators]
        denominator = sum(denominators)
        if any(count < 0 for count in denominators) or denominator < observed:
            raise ValueError("invalid accumulation token counts")
    return sum(sums) / max(1, denominator)


def _center_logits(row):
    values = [float(x) for x in (row.detach().tolist() if hasattr(row, "detach") else row)]
    if not values or any(not math.isfinite(x) for x in values):
        raise ValueError("expected nonempty finite logits")
    maximum = max(values)
    return [x - maximum for x in values]


def _logsumexp(values):
    maximum = max(values, default=-math.inf)
    if maximum == -math.inf:
        return maximum
    return maximum + math.log(math.fsum(math.exp(x - maximum) for x in values))


def log_topk_tail_logprobs_fp64(logits_row, k=128):
    """Return log masses, using -inf for an empty or zero-mass tail."""
    values = _center_logits(logits_row)
    k = index(k)
    if k < 0:
        raise ValueError("k must be nonnegative")
    ranked = sorted(range(len(values)), key=lambda i: (-values[i], i))
    top, tail = ranked[:k], ranked[k:]
    norm = _logsumexp(values)
    return dict(topk_token_ids=top, topk_logprobs=[values[i] - norm for i in top],
                tail_logprob=_logsumexp([values[i] for i in tail]) - norm)


def _calibrate(labeled_logits):
    # Held-out input is (logit rows, target IDs). NLL is convex in inverse T.
    rows = [(_center_logits(row), index(target))
            for row, target in zip(*labeled_logits, strict=True)]
    if not rows or any(not 0 <= target < len(row) for row, target in rows):
        raise ValueError("calibration requires valid held-out target IDs")

    def derivative(scale):
        terms = []
        for row, target in rows:
            weights = [math.exp(scale * x) for x in row]
            expected = math.fsum(x * w for x, w in zip(row, weights) if w)
            terms.append(expected / math.fsum(weights) - row[target])
        return math.fsum(terms)

    # Finite bounds also cover separable and uniform-optimum data.
    lo, hi = 1e-6, 1e6
    if derivative(1.0) == 0:
        scale = 1.0
    else:
        for _ in range(80):
            mid = (lo + hi) / 2
            if derivative(mid) > 0:
                hi = mid
            else:
                lo = mid
        scale = (lo + hi) / 2
    nll = math.fsum(_logsumexp([scale * x for x in row]) - scale * row[target]
                    for row, target in rows) / len(rows)
    return math.exp(nll), 1 / scale


def compute_npo_forgetting_metrics(base_nlls, post_nlls, base_logits_temp_opt=None, post_logits_temp_opt=None):
    """Report perplexity deltas. Supply (held-out logits, target IDs) for each model."""
    base, post = [float(x) for x in base_nlls], [float(x) for x in post_nlls]
    if (not base or len(base) != len(post)
            or any(not math.isfinite(x) or x < 0 for x in base + post)):
        raise ValueError("expected paired finite, nonnegative NLLs")
    if (base_logits_temp_opt is None) != (post_logits_temp_opt is None):
        raise ValueError("supply calibration data for both models")
    base_ppl, post_ppl = math.exp(math.fsum(base) / len(base)), math.exp(math.fsum(post) / len(post))
    calibrated = base_logits_temp_opt is not None
    bp, bt = _calibrate(base_logits_temp_opt) if calibrated else (base_ppl, 1.0)
    pp, pt = _calibrate(post_logits_temp_opt) if calibrated else (post_ppl, 1.0)
    delta, adjusted = post_ppl - base_ppl, pp - bp
    return {"base_ppl": base_ppl, "post_ppl": post_ppl, "base_ppl_calibrated": bp,
            "post_ppl_calibrated": pp, "base_temperature": bt, "post_temperature": pt,
            "temperature_calibrated": calibrated, "dPPL": delta, "dPPL*": adjusted,
            "sharpening_gap": delta - adjusted}


def attach_colab_training_metrics(receipt, packing_stats, forgetting_metrics, logprob_summary):
    """Attach versioned JSON telemetry. A null log mass represents negative infinity."""
    trace = dict(logprob_summary)
    if "topk_logprobs" in trace:
        trace["topk_logprobs"] = [None if x == -math.inf else x for x in trace["topk_logprobs"]]
    if trace.get("tail_logprob") == -math.inf:
        trace["tail_logprob"] = None
    receipt[TELEMETRY_KEY] = dict(schema_version=SCHEMA_VERSION, packing=dict(packing_stats),
                                  forgetting=dict(forgetting_metrics), logprobs=trace)
    return receipt


def iter_packed_supervision(examples, max_tokens, alignment=1):
    """Yield THD layouts and per-sample predictor offsets and supervised targets."""
    batches = karmarkar_karp_dynamic_batch(
        [len(ids) for ids, _ in examples], max_tokens, alignment=alignment)
    for batch in batches:
        layout = pack_flat_sequences([examples[i][0] for i in batch], alignment)
        supervision = []
        for slot, sample in enumerate(batch):
            ids, labels = examples[sample]
            if len(ids) != len(labels):
                raise ValueError("input and label lengths differ")
            start = layout["physical_cu_seqlens"][slot]
            offsets, targets = [], []
            for position, label in enumerate(labels[1:]):
                offset = start + position
                if label != -100 and layout["label_shift_mask"][offset]:
                    offsets.append(offset)
                    targets.append(label)
            supervision.append((sample, offsets, targets))
        yield layout, supervision


def packed_token_nll(model, layout, supervision, packed_forward):
    """Call a THD backend returning [physical_tokens, hidden_size] hidden states.

    The backend must enforce the physical segment boundaries, with logical lengths
    excluding alignment padding. Apply the LM head only at supervised predictors.
    """
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = packed_forward(base, layout)
    offsets = [offset for _, positions, _ in supervision for offset in positions]
    targets = [target for _, _, targets in supervision for target in targets]
    positions = torch.tensor(offsets, dtype=torch.long, device=hidden.device)
    labels = torch.tensor(targets, dtype=torch.long, device=hidden.device)
    logits = base.lm_head(hidden[positions]).float()
    losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    return losses.split([len(labels) for _, _, labels in supervision])
