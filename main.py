#! /usr/bin/env python
"""
Fine-tuning the MInDS-14 dataset
"""

import torch
import evaluate
import numpy as np

from datasets import load_dataset, Audio
from transformers import AutoProcessor

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


@dataclass
class DataCollatorCTCWithPadding:
    """
    Adapting the DataCollatorWithPadding.
    """
    processor: AutoProcessor
    padding: Union[bool, str] = "longest"

    def __call__(self, features: list[dict[str, Union[list[int], torch.Tensor]]]):
        input_features = [{"input_values": feature["input_values"][0]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        batch = self.processor.pad(input_features, padding=self.padding, return_tensors="pt")
        labels_batch = self.processor.pad(labels=label_features, padding=self.padding, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

proc = AutoProcessor.from_pretrained("facebook/wav2vec2-base")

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


def uppercase(example: dict):
    """
    Given an audio example, return its transcription in uppercase.

    :param dict example: one row in the audio dataset
    :return dict: uppercase version of the transcription in the example
    """
    return {"transcription": example["transcription"].upper()}


def extract_inputs(batch):
    """
    Given a subset of the dataset, return only its audio data, sampling rate, and transcription.
    Originally called prepare_dataset in the tutorial.

    NOTE: "transcription" will be converted to "labels"in the processing step

    :param datasets.formatting.formatting.LazyRow batch: the subset of the data to process
    :return transformers.feature_extraction_utils.BatchFeature batch: the processed subset
    """
    audio = batch["audio"]
    batch = proc(audio["array"], sampling_rate=audio["sampling_rate"], text=batch["transcription"])
    batch["input_length"] = len(batch["input_values"][0])
    return batch


def compute_metrics(pred):
    pred_logits = pred.predictions
    pred_ids = np.argmax(pred_logits, axis=-1)
    pred.label_ids[pred.label_ids == -100] = proc.tokenizer.pad_token_id
    pred_str = proc.batch_decode(pred_ids)
    label_str = proc.batch_decode(pred.label_ids, group_tokens=False)
    wer_score = wer.compute(predictions=pred_str, references=label_str)
    return {"wer": wer_score}


def main():
    """
    load and process the data
    """
    minds = prepare_dataset(path="PolyAI/minds14", name="en-GB", subset="train[:200]", ratio=0.2)
    minds = minds.remove_columns(["english_transcription", "intent_class", "lang_id"])
    minds = minds.cast_column("audio", Audio(sampling_rate=16_000))
    minds = minds.map(uppercase)
    encoded_minds = minds.map(extract_inputs, remove_columns=minds.column_names["train"], num_proc=4)

    # instantiate the data collator?
    data_collator = DataCollatorCTCWithPadding(processor=proc, padding="longest")

    # load WER evaluation
    wer = evaluate.load("wer")

if __name__ == "__main__":
    main()
