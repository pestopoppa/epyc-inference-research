"""Synthetic serving residency proofs and sampler."""

from autokernel.loop import residency


def _proof(*, peak: int = 8 << 30, median: int | None = None, samples: int = 40,
           vram_reads: int | None = None, kfd: int = 1) -> dict:
    """A synthetic `residency.Sampler.proof`, in the shape the real sampler emits."""
    median = peak if median is None else median
    vram_reads = samples if vram_reads is None else vram_reads
    return {"peak_vram_bytes": peak, "median_vram_bytes": median,
            "vram_reads": vram_reads, "peak_kfd_processes": kfd,
            "sclk_min_mhz": 1700, "sclk_max_mhz": 1700, "clock_stable": True,
            "samples": samples,
            "resident": peak >= residency.RESIDENT_FLOOR_BYTES}


def _sampler_class(proof: dict, made: list | None = None):
    """A stand-in for `residency.Sampler`: no thread, no sysfs, synthetic samples."""

    class _Stub:
        def __init__(self) -> None:
            self._proof = dict(proof)
            if made is not None:
                made.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        @property
        def proof(self) -> dict:
            return dict(self._proof)

    return _Stub
