
!! fix with test path file !!
test predictions:  python task7_train.py --predict --devx /path/dev.X --model /path/final_model.npz --path dev_predictions.CT

produce model: python task7_train.py --train --trainx /path/train.X --trainy /path/train.CT --devx /path/dev.X --devy /path/dev.CT --model final_model.npz