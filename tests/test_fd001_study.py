import numpy as np
import torch
from ml.common.labels import load_fd001_train
from ml.lstm.study import signals, windows, penalty
from streaming.windowing import EngineRollingBuffer


def test_training_only(tmp_path):
    rows = [[1, cycle, *([1]*24)] for cycle in range(1,131)]
    np.savetxt(tmp_path/"train_FD001.txt",rows,fmt="%d")
    data = load_fd001_train(tmp_path)
    assert data.RUL_uncapped.iloc[0] == 129
    assert data.RUL.iloc[0] == 125
    assert data.RUL.iloc[-1] == 0


def test_prefix_and_aggregate():
    data = load_fd001_train().iloc[:100].copy()
    ends = np.array([0,9,38,39,40])
    for mode in ["ema","initial","delta","raw"]:
        feature = signals(data,mode)
        result = windows(torch.tensor(feature.to_numpy()), data.cycle.to_numpy(), ends, 40)
        for i,end in enumerate(ends):
            prefix = signals(data.iloc[:end+1],mode).tail(40).to_numpy()
            expected = np.pad(prefix,((40-len(prefix),0),(0,0)),mode="edge")
            np.testing.assert_allclose(result[i].numpy(),expected)
    np.testing.assert_allclose(penalty(np.array([0,10,-13])),[0,np.e-1,np.e-1])


def test_interleaved_replay():
    buffer = EngineRollingBuffer(window_size=40,ema_warmup=360,min_cycles_to_predict=1)
    for cycle in [38,40,39,40]:
        update = buffer.add(dict(engine_id=1,cycle=cycle,s2=cycle))
        if cycle == 39:
            assert [r["cycle"] for r in update.window] == [38,39,40]
        buffer.add(dict(engine_id=2,cycle=cycle,s2=0))
    assert update.window is None
    restored = EngineRollingBuffer(window_size=40,ema_warmup=360,min_cycles_to_predict=1)
    restored.restore(1,buffer.history(1))
    assert restored.add(dict(engine_id=1,cycle=40,s2=40)).is_duplicate
    assert [r["cycle"] for r in restored.add(dict(engine_id=1,cycle=41,s2=41)).window] == [38,39,40,41]
