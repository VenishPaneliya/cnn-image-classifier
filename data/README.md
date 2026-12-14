# Dataset

Put images in one folder per class. Folder names become the class names, in
alphabetical order; the second one is the "positive" class the model scores.

```
data/raw/
├── happy/   *.jpg, *.jpeg, *.png, *.bmp
└── sad/     *.jpg, *.jpeg, *.png, *.bmp
```

The original dataset had 303 images scraped from image search. Images are not
committed to git. Unreadable or unsupported files are skipped during training
and listed in the log.
