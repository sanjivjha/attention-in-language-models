# Attention in Language Models: companion code

Companion code for *Attention in Language Models: Where the Weight Goes* by Sanjiv Kumar Jha (Step by Step series, 2026). Every derived number in the book is recomputed by a script here, and every model configuration value is re-read from its published source.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/verify_numbers.py    # recomputes every derived number in the book (142 checks)
python code/check_configs.py     # re-reads the model configs from Hugging Face (needs network)
```

`code/test_listings.py` runs every Python listing in the book and checks what each prints. It reads the chapter files of the manuscript, so it runs from the book folder, not from this repo alone; the listings themselves are short and can be copied from the book and run on a laptop CPU.

No data files are needed: every number comes from published configuration files, papers and technical reports, each named where it is used in the book.
