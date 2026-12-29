import json

DATA_DIR = "/home/nicolas/camma/external/endoscapes"

def load_labels(json_path):
    """Return a list of (file_name, [c1, c2, c3]) with 0/1 labels"""
    
    with open(json_path, "r") as f:
        data = json.load(f)

    samples = []
    for image in data["images"]:     
        name = image["file_name"]
        scores = image["ds"]           #the experts' labels for CV1,2,3
        label = [int(s>0.5) for s in scores]    #majority vote: 1 if score>0.5, else 0
        samples.append((name,label))
    return samples


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        samples = load_labels(f"{DATA_DIR}/split/annotation_ds_coco.json")
        print(split, len(samples))
        print(samples[:3])