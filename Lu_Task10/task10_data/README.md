# task10_eurosat_lite

EuroSAT-Lite: 5 look-alike EuroSAT land-use classes, downsampled from 64x64 to 32x32 by 2x2 averaging; 1,000 images per class. Predict the class.

Stratified 70/20/10 split: exactly 700/200/100 images per class. Images are drawn from the matching split of task 15, so the two tasks never share an image across different splits.

| Split | Rows | Share |
| --- | --- | --- |
| train | 3500 | 70.0% |
| dev | 1000 | 20.0% |

| Class | train | dev |
| --- | --- | --- |
| 0 = AnnualCrop | 20.0% | 20.0% |
| 1 = PermanentCrop | 20.0% | 20.0% |
| 2 = HerbaceousVegetation | 20.0% | 20.0% |
| 3 = Highway | 20.0% | 20.0% |
| 4 = River | 20.0% | 20.0% |

**Files:** `{train,dev}.X` and `.CT`. `classes.txt` maps label ids to class names.

**Layout:** each `.X` line is one 32x32 RGB image: 3072 integers in 0-255, in row-major
pixel order with the three channels of each pixel together, i.e. index
`(row * 32 + col) * 3 + channel` (channel 0 = R, 1 = G, 2 = B). In numpy:
`X.reshape(-1, 32, 32, 3)`.

This package holds the train and dev splits. Test inputs are released separately; see the course schedule.
