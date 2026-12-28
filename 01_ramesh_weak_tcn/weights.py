import numpy as np
from data import load_labels, path_train

def class_weights(sequences: list[np.ndarray], C: int): 
    #computes the class weights for the loss
    #sequences[i] = phases, C = number of classes
    w = np.zeros(C)
    phase = np.concatenate(sequences)
    frequencies = np.bincount(phase, minlength=C)
    frequencies = frequencies/len(phase)
    median = np.median(frequencies[frequencies>0])
    for c in range(C):
        if frequencies[c]>0:
            w[c] = median/frequencies[c]
    return w


if __name__ == "__main__":
    mini = [np.array([0,0,0,0,0,0,1,1,1]),np.array([2])]
    print(class_weights(mini,4))

    labels_train = load_labels(path_train)
    phases = [labels_train[v]["phase"] for v in labels_train]
    w = class_weights(phases,12)
    print(np.round(np.array([w[1],w[11]]),2))



