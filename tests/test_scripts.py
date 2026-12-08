"""End-to-end smoke tests of the scripts on fake data, CPU, a tiny ViT. No downloads."""
import json

import torch

import eval_cls
import plot_results
import train_dino
import train_supervised
from dinosmall.utils import read_jsonl
from tests.conftest import TINY

DINO_ARGS = ["--data", "fake", "--fake_size", "8", "--batch_size", "4", "--arch", TINY,
             "--global_size", "32", "--local_size", "16", "--local_crops_number", "2", "--out_dim", "64",
             "--num_workers", "0", "--device", "cpu", "--warmup_epochs", "1", "--eval_every", "1"]


def test_train_dino_runs_and_resumes(tmp_path):
    out = tmp_path / "dino"
    train_dino.main(DINO_ARGS + ["--out", str(out), "--epochs", "2"])
    log = read_jsonl(out / "log.jsonl")
    assert [r["epoch"] for r in log] == [0, 1]
    assert all(k in log[-1] for k in ("loss", "teacher_entropy", "kl", "knn"))

    train_dino.main(DINO_ARGS + ["--out", str(out), "--epochs", "3"])  # resumes at epoch 2
    assert [r["epoch"] for r in read_jsonl(out / "log.jsonl")] == [0, 1, 2]


def test_teacher_follows_student_by_ema(tmp_path):
    out = tmp_path / "copy"
    train_dino.main(DINO_ARGS + ["--out", str(out), "--epochs", "1", "--momentum_teacher", "0", "--eval_every", "0"])
    ckpt = torch.load(out / "checkpoint.pth", weights_only=False)
    for key, value in ckpt["student"].items():  # momentum 0: teacher == student after each step
        assert torch.equal(value, ckpt["teacher"][key]), key


def test_ablation_flags_run(tmp_path):
    train_dino.main(DINO_ARGS + ["--out", str(tmp_path / "abl"), "--epochs", "1", "--no-use_centering",
                                 "--local_crops_number", "0", "--no-fp16", "--eval_every", "0"])
    assert len(read_jsonl(tmp_path / "abl" / "log.jsonl")) == 1


def test_supervised_and_eval_cls(tmp_path):
    out = tmp_path / "sup"
    train_supervised.main(["--out", str(out), "--data", "fake", "--fake_size", "8", "--batch_size", "4",
                           "--arch", TINY, "--size", "32", "--epochs", "1", "--warmup_epochs", "1",
                           "--num_workers", "0", "--device", "cpu"])
    assert "val_acc" in read_jsonl(out / "log.jsonl")[0]

    results = tmp_path / "results"
    eval_cls.main(["--backbone", str(out / "checkpoint.pth"), "--name", "E3", "--data", "fake", "--fake_size", "8",
                   "--size", "32", "--num_workers", "0", "--linear_epochs", "2", "--device", "cpu",
                   "--results_dir", str(results)])
    values = json.loads((results / "E3.json").read_text())
    assert 0 <= values["knn"] <= 1 and 0 <= values["linear"] <= 1

    (results / "E1.json").write_text(json.dumps({"knn": 0.5, "pet_jaccard_mean_attn": 40.0}))
    figures = tmp_path / "figures"
    plot_results.main(["--results_dir", str(results), "--out", str(figures)])
    assert "| E1 | 50.0 |" in (figures / "summary.md").read_text()
    assert (figures / "scatter.png").exists()
