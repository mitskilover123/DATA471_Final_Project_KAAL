produce model: python3 task01.py --train --trainx /path_to/train.X --trainy /path_to/train.CT --devx /path_to/dev.X --devy /path_to/dev.CT --model task01_model.npz

predict model: python3 task01.py --predict --devx /path_to/test.X --model /path_to/task01_model.npz --path task1_predictions.CT