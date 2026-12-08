"""DINO loss: cross-entropy between the centred, sharpened teacher and the student."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOLoss(nn.Module):
    """
    Teacher sees the 2 global crops; the student sees all crops. Every (teacher crop, student crop)
    pair with different crops adds -sum(P_teacher * log P_student).

    Two tricks stop collapse:
      centering  - subtract a running mean (`center`) from the teacher outputs
      sharpening - a low teacher temperature (0.04 -> 0.07 warm-up), student temperature 0.1
    use_centering=False is an ablation (the paper shows collapse without it).
    """

    def __init__(self, out_dim, n_crops, warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs,
                 epochs, student_temp=0.1, center_momentum=0.9, use_centering=True):
        super().__init__()
        self.n_crops = n_crops
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.use_centering = use_centering
        self.register_buffer("center", torch.zeros(1, out_dim))
        warmup = np.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs)
        rest = np.full(max(0, epochs - warmup_teacher_temp_epochs), teacher_temp)
        self.teacher_temps = np.concatenate([warmup, rest])

    def teacher_temp(self, epoch):
        return float(self.teacher_temps[min(epoch, len(self.teacher_temps) - 1)])

    def forward(self, student_out, teacher_out, epoch):
        """Returns (loss, mean entropy of the teacher distribution). loss - entropy = mean KL."""
        student_logp = F.log_softmax(student_out / self.student_temp, dim=-1).chunk(self.n_crops)
        teacher_p = F.softmax((teacher_out - self.center) / self.teacher_temp(epoch), dim=-1).detach()

        terms = []
        for t_idx, p in enumerate(teacher_p.chunk(2)):
            for s_idx, logq in enumerate(student_logp):
                if s_idx != t_idx:  # never compare a crop with itself
                    terms.append(-(p * logq).sum(-1).mean())
        loss = torch.stack(terms).mean()
        entropy = -(teacher_p * torch.log(teacher_p + 1e-12)).sum(-1).mean()

        self.update_center(teacher_out)
        return loss, entropy.detach()

    @torch.no_grad()
    def update_center(self, teacher_out):
        if self.use_centering:
            batch_center = teacher_out.mean(dim=0, keepdim=True)
            self.center.mul_(self.center_momentum).add_(batch_center, alpha=1 - self.center_momentum)
