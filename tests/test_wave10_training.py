"""Test supervision and trainable-parameter accounting without fitting models."""
import pytest

from pde_wm.wave10.observer import Observer
from scripts.check_wave10_training import NET,TASKS,param_count,summarise


@pytest.mark.parametrize("task",TASKS)
def test_observer_coefficients_include_both_gru_biases(task):
    s,d=TASKS[task]
    for arm in NET:
        instance=Observer(s,8 if arm=="direct" else d,8)
        assert sum(v.numel() for v in instance.parameters() if v.requires_grad)==param_count(s,d,arm)
    assert param_count(s,d,"fir")=={"ks":1544,"turb":2568,"jets":5128}[task]


def test_final_frame_has_a_label_but_no_outgoing_command():
    shards=[dict(input_id=str(i),stream_id=str(10+i),split="train_100",n=256,horizon=192,
                 physical=0,nonfinite=0,usable=49152) for i in range(8)]
    origin=summarise(shards)
    assert origin["valid_labels"]==2048*193 and origin["masked_labels"]==0
    shards[0].update(physical=1)
    assert summarise(shards)["masked_labels"]==1
    shards[1].update(physical=1,nonfinite=1,usable=49142)
    assert summarise(shards)["masked_labels"]==12
    assert summarise(shards)["alarm_paths"]==2
    with pytest.raises(ValueError):
        summarise(shards[:7]+[shards[0]])
    shards[1]["split"]="test_id"
    with pytest.raises(ValueError):
        summarise(shards)
