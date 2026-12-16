import torch
from src.data import prepareData
from src.model import packetClassifier
from src.train import trainModel

def main():
    trainX, testX, trainY, testY = prepareData() # get network traffic dataset

    # check how much input columns there is and each packet has
    inputSize = trainX.shape[1]

    # build the neural network and optimize (on cpu)
    model = packetClassifier(inputSize)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    trainModel(model, optimizer, trainX, trainY, testX, testY, epochs=30)
    
if __name__ == "__main__":
    main()