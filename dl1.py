import torch 
import torch.nn as nn

x =torch.tensor ([[0.0], [1.0], [2.0], [3.0]])
y =torch.tensor ([[0.0], [2.0], [4.0], [6.0]])
model=nn.Sequential(
    nn.Linear(1,8),
    nn.ReLU(),
    nn.Linear(8,1)
)

loss_fn=nn.MSELoss()

optimizer=torch.optim.SGD(model.parameters(),lr=0.01)


for epoch in range(1000):
  pred= model(x)
  loss=loss_fn(pred,y)


  optimizer.zero_grad()
  loss.backward()
  optimizer.step()


  if epoch % 100==0:
    print(loss.item())
