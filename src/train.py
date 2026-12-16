import torch
from torch import nn

def trainModel(model, optimizer, trainX, trainY, testX, testY, passes=15):
    criterion = nn.CrossEntropyLoss()

    print("TRAINING STARTED")
    for passing in range(passes):
        model.train() # training mode
        logits = model(trainX)
        loss = criterion(logits, trainY)

        # learn from mistakes and modify weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # every 3 passes we will run a quiz to test accuracy
        if (passing+1) % 20 == 0 or passing == passes -1:
            model.eval() # put it into a testing mode

            with torch.no_grad(): # we dont want to track gradients during testing
                testLogit = model(testX)
                predictions = torch.argmax(testLogit, dim=1) # check if its normal or attack
                accuracy = (predictions == testY).float().mean().item() * 100 # predict to real answers

            print(f"Pass {passing}/{passes} | Loss: {round(loss.item(),4)} | Accuracy: {round(accuracy, 2)}%")
    print("TRAINING FINISHED")