import torch
import torch.nn.functional as Fn 
#B: batch size, C: number of classes, T: total time, P; number of phases

def step_loss(logit,step_gt,w_step):
    #logit: (B,C,T), step_gt: (B,T), w_step: (C,)
    return Fn.cross_entropy(logit,step_gt,weight=w_step)

def DEP_loss(logit,phase_gt,w_phase,M):
    #logit: (B,C,T), phase_gt: (B,T), w_phase: (P,), M: (P,C)
    probs = torch.softmax(logit,dim=1)
    probs = M @ probs
    log_probs = torch.log(probs + 1e-8)
    #cross_entropy = softmax + log + nll
    #negative log-likelihood takes the log-prob of the true class, flips the sign, and takes the average.
    return Fn.nll_loss(log_probs,phase_gt,weight=w_phase)