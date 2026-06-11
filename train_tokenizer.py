"""Train the byte-level BPE tokenizer (vocab=32k) on TinyStories.

Usage:
    python train_tokenizer.py --out tokenizer.json --sample 500000
"""
import argparse

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tokenizer.json")
    ap.add_argument("--vocab_size", type=int, default=32000)
    ap.add_argument("--sample", type=int, default=500_000,
                    help="stories to train on; 32k vocab converges well before the full 2.1M")
    args = ap.parse_args()

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],          # id 0 — doc separator / BOS+EOS
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    def corpus():
        for i, ex in enumerate(ds):
            if i >= args.sample:
                break
            yield ex["text"]

    tok.train_from_iterator(corpus(), trainer=trainer, length=args.sample)
    tok.save(args.out)
    print(f"vocab={tok.get_vocab_size()} saved -> {args.out}")


if __name__ == "__main__":
    main()
