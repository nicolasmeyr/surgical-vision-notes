import pickle
import numpy as np

path_train = "../external/MultiBypass140/labels/strasbourg/labels_by70_splits/labels/train/1fps_100_0.pickle"
path_test = "../external/MultiBypass140/labels/strasbourg/labels_by70_splits/labels/test/1fps_0.pickle"
path_val = "../external/MultiBypass140/labels/strasbourg/labels_by70_splits/labels/val/1fps_0.pickle"
#type: <class 'dict'>
#len: 40
#data["SBP01"][0]: {'Frame_id': 'SBP01_00000001', 'Original_frame_id': 0, 'Phase_gt': 0, 'Step_gt': 1, 'unique_id': 10000}

def load_labels(path):
    #labels[video] = dict('phase': list, 'step': list)
    with open(path, "rb") as f:
        data = pickle.load(f)
    labels = {}
    for video in data:
        frames = data[video]
        phase = np.array([image['Phase_gt'] for image in frames])
        step = np.array([image['Step_gt'] for image in frames])
        labels[video] = {'phase': phase, 'step': step}
    return labels



if __name__ == "__main__":
    labels_train = load_labels(path_train)
    labels_val = load_labels(path_val)
    labels_test = load_labels(path_test)

    print(f"train:",len(labels_train), "val:",len(labels_val), "test:",len(labels_test))
    for labels in [labels_train,labels_val,labels_test]:
        for v in labels:
            assert len(labels[v]['phase']) == len(labels[v]['step'])