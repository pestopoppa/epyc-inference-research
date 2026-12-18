#!/usr/bin/env python3
"""Regenerate the .ipynb files from the percent-format scripts (stdlib only)."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ("colab_df2_ft1_qwen4_realign.py", "colab_df2_block16_sweep.py",
           "colab_flashhead_qwen4_cluster_fit.py", "colab_selector_fit.py",
           "colab_photon_kv_compressor_27b.py", "colab_tsuki_qwen4_smoke.py",
           "colab_dspruce_correction_head.py", "colab_distill_dwc_cdopd.py")


def to_notebook(source: str) -> dict:
    cells = []
    for chunk in re.split(r"^# %%", source, flags=re.M)[1:]:
        header, _, body = chunk.partition("\n")
        markdown = "[markdown]" in header
        lines = body.strip("\n").split("\n")
        if markdown:
            lines = [re.sub(r"^# ?", "", ln) for ln in lines]
        cell = {"cell_type": "markdown" if markdown else "code", "metadata": {},
                "source": [ln + "\n" for ln in lines[:-1]] + lines[-1:]}
        if not markdown:
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}}}


def render(script: str) -> str:
    return json.dumps(to_notebook((HERE / script).read_text()), indent=1) + "\n"


if __name__ == "__main__":
    for s in SCRIPTS:
        (HERE / s).with_suffix(".ipynb").write_text(render(s))
