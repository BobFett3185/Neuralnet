import torch 
import numpy as np

D_in =1 
N= 5
D_out =1 
X = torch.randn(N, D_in) # random generated input data tensors


#using torch .nn to streamline the process 
linearLayer = torch.nn.Linear(in_features = D_in, out_features = D_out)
# has weight and bias built into it

print(f"Layer's weight: {linearLayer.weight}\n")
print(f"Layer's bias: {linearLayer.bias}\n")

# forward pass 
y_hat_nn = linearLayer(X)

print(f"First pass output: {y_hat_nn}")

'''
What is a parameter?
A special tensor that 
- requires_grad is true by default
- autoregisters with the model 
- handles all the bookkeeping 

Linear models are powerful but are constrained by their linear nature 
so we have to introduce non linearity 
'''


# to capture nonlinear relationships we use an activation function 

relu = torch.nn.ReLU()
sample = torch.tensor([-2.0 ,-0.5,0.5,3.0,1.4])
activated = relu(sample)
 
print(sample)
print(activated)

# ReLU(x) = max(0,x)

gelu = torch.nn.GELU() # smoother activation function 
activate2 = gelu(sample)

print(activate2)


#nn.softmax  converts logits to a probability distribution 
# used for final output layer in classification problem 

softmax = torch.nn.Softmax(dim = -1)
logits = torch.tensor([[1.0,3.0,0.5,1.5],[-1.0,2.0,1.0,0.0]])

probability = softmax(logits) # will convert to a prob distribution

print(f"Prob DIst: {probability}")

# more building blocks for LLMs and other models 

#NN.embedding: turn word to embedding vector, learnable lookup table, each word is a unique vector

vocab =10 
embeddingSize =3
embeddingLayer = torch.nn.Embedding(vocab, embeddingSize)
inputId = torch.tensor([[1,5,0,8]])
wordVectors = embeddingLayer(inputId)

print(inputId)
print(wordVectors)


# NN.layerNorm -- prevents valyes from exploding/vanishing 

normLayer = torch.nn.LayerNorm(normalized_shape =3)
inputFeatures= torch.tensor([[1.0,2.0,3.0],[4.0,5.0,6.0]])
normalized = normLayer(inputFeatures)

print(f"\n {inputFeatures}")
print(f"\n {normalized}")

#NN.dropout -- prevents overfitting by randomly zeroing neurons during training

dropoutLayer = torch.nn.Dropout(p=0.5)
inputTensor = torch.ones(1,10)

# activate dropout for training
dropoutLayer.train()
outputDuringTrain = dropoutLayer(inputTensor)

#deactiate for evaluation/prediciton
dropoutLayer.eval()
outputDuringEval = dropoutLayer(inputTensor)

print("Using dropout")
print(outputDuringTrain)


#nn.module -- instruction booklet and baseplate , standard structure 

# __init__ defines layers
# forward connects layers
# we can rebuild our model with these


'''

# use  optimizer to optimize 
import torch.optim as optim

learning_rate = 0.01 

# create an adam optimizer
optimizer = optim.Adam(model.parameters(), lr = learning_rate)

lossFn = nn.MSELoss()
-------------------------------------

 3 line mantra for parameter update and gradient reset

 optimizer.zero_grad()
 loss.backward()
 optimizer.step()

 ALso we replace the forward pass with 
 y_hat = model(x)

 And the loss calculation is now
 lossFn(y_hat, y_true))

 So we have greatly simplified our training loop

 
final clean training loop:

for epoch in range(epochs):
    y_hat = model(x)
    loss =  lossFn(y_hat, y_true))

    # 3 line mantra 
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 ==0:
        print epoch, loss ...



'''

# feed forward network in LLM is the same kind of thing
# the 5 step framework is the exact same but scaled up

'''
PyTorch gives you:

Layers: nn.Linear, nn.Conv2d, nn.LSTM, etc. (pre-built operations)
Loss functions: nn.MSELoss, nn.CrossEntropyLoss, etc.
Optimizers: SGD, Adam, RMSprop, etc. (handle weight updates)
Autograd: Automatic gradient computation
GPU support: .cuda() to move to GPU

'''