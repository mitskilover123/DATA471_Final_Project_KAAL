## Predicting
python /path/task10.py --predict --model /path/task10_cnn.pth --devx /path/test.X --preds /path/task10.CT
## Training
python /path/task10.py --train --trainx /path/train.X --trainy /path/train.CT --devx /path/dev.X --devy /path/dev.CT --model /path/task10_cnn.pth
## Requirements
numpy, scikit-learn, torch
