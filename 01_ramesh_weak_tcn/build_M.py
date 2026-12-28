#M matrix that maps a step vector on a phase vector
import numpy as np
import matplotlib.pyplot as plt
from data import load_labels,path_train

def build_M(labels:dict,P:int,S:int):
    M = np.zeros((P,S))
    for video in labels:
        phase = labels[video]['phase']
        step = labels[video]['step'] 
        for t in range(len(phase)):
            M[phase[t],step[t]] = 1
    return M

def shared_steps(M): # M: (P,S)
    #a step can belong to many phases
    columns = M.sum(axis=0)
    return np.where(columns>1)[0]

def normalized(M):
    columns = M.sum(axis=0)
    columns[columns == 0] = 1
    return M / columns 


if __name__ == "__main__":
    mini = {'V1': {'phase': np.array([0,0,0,1,1]), 
                   'step': np.array([0,1,1,1,2])}}
    print("example:",build_M(mini,2,3))
    
    labels_train = load_labels(path_train)
    M = build_M(labels_train, P=12, S=46)
    print(M.shape, M.sum())
    print("shared_steps in train:",shared_steps(M))
    M = normalized(M)
    print("normalized", M.shape, M.sum())
    plt.imshow(M)
    plt.xlabel("step")
    plt.ylabel("phase")
    plt.savefig("M.png")

