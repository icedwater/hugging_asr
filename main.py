#! /usr/bin/env python
"""
Fine-tuning the MInDS-14 dataset
"""

from datasets import load_dataset, Audio

def prepare_dataset(path: str, name: str, subset: str, ratio: float):
    """
    Take a subset of a given dataset and split it into train and test.

    :param str path: path to the dataset in huggingface
    :param str name: segment of the data we want to fine-tune
    :param str subset: subset of the segment to fine-tune
    :param float ratio: ratio to split the train and test data
    :return: the dataset to be used
    """
    dataset = load_dataset(path=path, name=name, split=subset)
    return dataset.train_test_split(test_size=ratio)

def main():
    """
    load and process the data
    """
    minds = prepare_dataset(path="PolyAI/minds14", name="en-GB", subset="train[:200]", ratio=0.2)
    minds = minds.remove_columns(["english_transcription", "intent_class", "lang_id"])
    print(minds)

if __name__ == "__main__":
    main()
