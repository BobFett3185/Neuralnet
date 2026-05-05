import torch 
import numpy as np


def testing():
    data = [[1,2,3],[4,5,6]]

    myTensor = torch.tensor(data)
    print(myTensor)


    # making a tensor based on a shape -- can fill them with 0s 1s or random
    shape = (2,3)
    ones = torch.ones(shape)
    print(ones)

    zeros = torch.zeros(shape, dtype = torch.int) # can also specify data type
    print(zeros)
    random = torch.randn(shape)
    print(random)

    # making tensor based on another tensor
    originalTensor = torch.tensor([[1,2],[3,4]])
    similar = torch.randn_like(originalTensor, dtype = torch.float)

    '''
    Tensor Attributes --

    .shape is tuple describing the dimensions

    .device is where the tensor lives -- either cpu or cuda

    .dtype is data type of tensor, default is float32 bc you need small adjustments

    Model parameters like weights and biases must be floats 

    Autograd is automatic differentiation -- built in gradient calculator
    turn it on using requires_grad = true
    Pytorch builds a computation graph for you when you do this :

    '''

    a = torch.tensor(2.0, requires_grad= True)
    b = torch.tensor(3.0, requires_grad= True)
    x = torch.tensor(4.0, requires_grad= True)

    y = a+b
    z = x * y
    print(z)

    '''
    Every tensor created by an operation has a special attribute 
    .grad_fn which points to the function that created it

    loss.backward eventually uses this to compute backward gradient
    '''

    '''
    Operations

    Element wise multiplication '*' tensors must have exact same shape 
    Matrix multiplication '@' #columns in m1 = # rows m2.... recall linear

    reduction is an operatin that reduces a tensor to a smaller number of elements
    such as sum() mean() and max()

    dim argument lets you choose which direction to collapse
    dim =0 collapses the rows and operates vertically
    dim =1 collapses the columns and operates horizontally 

    '''


    # selecting data 
    col2 = myTensor[:, 1] # gets the 2nd column 

    print(col2)

    #argmax
    # returns index of highest value

    scores = torch.tensor([[10,0,5,20,1],[1,30,2,5,0]])

    best = torch.argmax(scores, dim =1) #returns index of max of each row 
    print(best)

    #torch.gather for more specific retrival of data 

    data = torch.tensor([[10,0,5,20,1],[1,30,2,5,0], [12,13,15,16,17]])

    # we tell it what column to get from each row
    columnIndex = torch.tensor([[2], [0], [1]])
    # this goes to every row and collects the column index from each row
    selected = torch.gather(data, dim=1, index = columnIndex)

    print(selected)

    return



#----------------------------------------#
# ---- BUILDING A MODEL FROM SCRATCH---# 

#1st step: forward step -- model's first guess

# create data 

N= 10 # number of data pts

# dimension of input and output data
D_in =1 
D_out = 1

X = torch.randn(N, D_in) # random generated input data tensors

# create targets for y = 2x+1
trueW = torch.tensor([[2.0]])
true_b = torch.tensor([[1.0]])

#create our true y with a little added noise
y_true = X @ trueW + true_b + torch.randn(N, D_out)*0.1

#model will never see true w or true b 

# intiialize the models parameters -- w and b 
W = torch.randn(D_in, D_out, requires_grad= True)
b = torch.randn(1, requires_grad= True)

print(f"Initital weight W:\n {W}\n")
print(f"Initital bias b:\n {b}\n")

#implement a forward pass -- our first prediction based on random W&b
y_hat = X@W + b
print(f"Prediction (first3rows): \n{y_hat}\n")
print(f"Actual (first3rows):\n {y_true}\n")


#now we compare and adjust 
# use mean squared error loss function
error = y_hat- y_true 
squared_error = error**2
loss = squared_error.mean()

print(f"loss: {loss}")

# now to reduce the loss we have to do backward passes and calulcate gradients
loss.backward() # populated a .grad attribute for each w and b 

print(f"Gradient for w: {W.grad}")
print(f"Gradient for b: {b.grad}")

# gradients tell you the steepest slope
#observe the gradients -- points toward the steepest increase 
# We go the OPPOSITE direction to minimize loss 

# training loop 

'''
Theta (t+1) = Theta (t) - n* (Gradient of Loss)
n is the step size or learning rate

in code it looks like this
W_new = W_old - learning_rate * W.grad
b_new = b_old - learning_rate * b.grad

'''

learning_rate =0.01 
epochs = 100

W,b = torch.randn(1,1,requires_grad=True), torch.randn(1,requires_grad = True)

#training loop 
for epoch in range(epochs):
    y_hat = X@W + b # forward pass
    loss = torch.mean((y_hat-y_true)**2)

    #backwards pass
    loss.backward()

    with torch.no_grad(): # gradient descent 
        W-= learning_rate * W.grad
        b -= learning_rate * b.grad


    W.grad.zero_()
    b.grad.zero_()

    if epoch % 10 ==0:
        print (f"Epoch {epoch: 02d}: Loss = {loss.item():.4f}, W = {W.item():.3f}, b= {b.item():.3f}")

print(f"Final Parameters: W = {W.item():.3f}, b = {b.item():.3f}")
print(f"True Parameters: W =2, b=1")

'''
Loss should plumment and W and b should get closer to actual values

This works but it is messy and we had a small amount of parameters
Would be much harder with millions of params
'''
