import pytest
import torch
import torch.nn.functional as F

from dinosmall.loss import DINOLoss


def make_loss(n_crops=3, out_dim=8, **kw):
    args = dict(warmup_teacher_temp=0.05, teacher_temp=0.05, warmup_teacher_temp_epochs=0, epochs=2,
                student_temp=0.1, center_momentum=0.9)
    args.update(kw)
    return DINOLoss(out_dim, n_crops, **args)


def test_loss_matches_manual_cross_entropy():
    torch.manual_seed(0)
    B, n_crops = 4, 3
    student, teacher = torch.randn(n_crops * B, 8), torch.randn(2 * B, 8)
    loss, _ = make_loss(n_crops)(student, teacher, epoch=0)

    p_t = F.softmax(teacher / 0.05, -1).chunk(2)  # centre is still zero on the first call
    logp_s = F.log_softmax(student / 0.1, -1).chunk(n_crops)
    terms = [-(p_t[t] * logp_s[s]).sum(-1).mean() for t in range(2) for s in range(n_crops) if s != t]
    assert len(terms) == 4  # 2 teacher crops x 3 student crops, minus 2 same-crop pairs
    assert torch.allclose(loss, torch.stack(terms).mean())


def test_center_is_ema_of_teacher_mean():
    torch.manual_seed(0)
    fn = make_loss()
    teacher = torch.randn(4, 8)
    fn(torch.randn(6, 8), teacher, epoch=0)
    assert torch.allclose(fn.center, 0.1 * teacher.mean(0, keepdim=True))


def test_no_centering_ablation_keeps_center_zero():
    fn = make_loss(use_centering=False)
    fn(torch.randn(6, 8), torch.randn(4, 8), epoch=0)
    assert torch.count_nonzero(fn.center) == 0


def test_loss_equals_entropy_when_student_matches_teacher():
    """Cross-entropy = H(teacher) + KL; KL is 0 when both give the same distribution."""
    x = torch.randn(5, 8)
    fn = make_loss(n_crops=3, student_temp=0.05)
    loss, entropy = fn(x.repeat(3, 1), x.repeat(2, 1), epoch=0)
    assert loss.item() == pytest.approx(entropy.item(), abs=1e-5)


def test_teacher_temperature_warmup_schedule():
    fn = make_loss(warmup_teacher_temp=0.04, teacher_temp=0.07, warmup_teacher_temp_epochs=3, epochs=5)
    assert fn.teacher_temp(0) == pytest.approx(0.04)
    assert fn.teacher_temp(2) == pytest.approx(0.07)
    assert fn.teacher_temp(4) == pytest.approx(0.07)
    assert fn.teacher_temp(99) == pytest.approx(0.07)  # past the end: last value


def test_warmup_longer_than_training_does_not_crash():
    fn = make_loss(warmup_teacher_temp=0.04, teacher_temp=0.07, warmup_teacher_temp_epochs=30, epochs=2)
    assert 0.04 <= fn.teacher_temp(1) < 0.07


def test_without_multicrop_two_crops():
    loss, _ = make_loss(n_crops=2)(torch.randn(4, 8), torch.randn(4, 8), epoch=0)
    assert torch.isfinite(loss)
