from __future__ import annotations

import numpy as np
from pathlib import Path
import yaml

from cfeg.data.prepare_wearable import _impedance_for, _wearable_data


def test_publisher_electrode_and_stimulus_order():
    """EEG types from the university README; targets from Figshare stimuli PDF.

    Target2 is11.25Hz, not9.75Hz; EEG headband1 is dry. These physical
    mappings must survive refactors independently of tensor axis detection.
    """
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/data/wearable.yaml').read_text())
    assert cfg['electrode_types']==['dry','wet']
    np.testing.assert_allclose(cfg['class_frequencies'],
        [9.25,11.25,13.25,9.75,11.75,13.75,10.25,12.25,14.25,10.75,12.75,14.75])
    np.testing.assert_allclose(cfg['class_phases'],np.repeat([0,.5,1,1.5],3)*np.pi)


def test_wearable_axis_detection_accepts_matlab_and_reversed_storage():
    expected = np.zeros((8, 710, 2, 10, 12), dtype=np.float32)
    assert _wearable_data({"data": expected}).shape == expected.shape
    reversed_data = np.moveaxis(expected, range(5), tuple(reversed(range(5))))
    assert _wearable_data({"data": reversed_data}).shape == expected.shape


def test_wearable_impedance_selects_block_electrode_subject():
    impedance = np.arange(8 * 10 * 2 * 102, dtype=np.float32).reshape(8, 10, 2, 102)
    selected = _impedance_for(impedance, subject=4, electrode=1, block=3)
    np.testing.assert_array_equal(selected, impedance[:, 3, 1, 4])
