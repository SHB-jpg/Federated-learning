import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import random
import copy
import time

#检测是否有GPU，并使用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

clients_num = 10#用户端数量为10
client_per_round = 3#每次聚合取3个客户端
num_communication_rounds=100#一共聚合10次
local_epochs = 1#客户端本地训练一个epoch
learning_rate = 0.0001#学习率为0.001
batch_size = 32#一个batch32条数据

SEED=66#设置随机数种子为66
torch.manual_seed(SEED)#为pytorch在CPU设置随机数种子
np.random.seed(SEED)#为np设置随机数种子
random.seed(SEED)#为random设置随机数种子
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)#为pytorch在GPU设置随机数种子
    torch.backends.cudnn.deterministic=True#确保复现
    torch.backends.cudnn.benchmark=False#确保复现

class SimpleCNN(nn.Module):#一个简单的CNN
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)#卷积层
        self.relu1 = nn.ReLU()#激活函数
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)#池化层

        self.fc1 = nn.Linear(16 * 14 * 14, 128)#全连接层
        self.relu2 = nn.ReLU()#激活函数
        self.fc2 = nn.Linear(128, 10)#全连接层

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x=x.view(-1, 16 * 14 * 14)#将多维特征展平为一维
        x = self.fc1(x)
        x=self.relu2(x)
        x = self.fc2(x)
        return x

class Client:#定义客户端
    def __init__(self, client_id, dataset_subset, c_k_initial):
        self.client_id = client_id#初始化client_id
        self.model = SimpleCNN().to(device)#设置客户端模型为CNN，并传到GPU
        self.c_k=c_k_initial
        self.global_c=None
        # 设置客户端数据加载器，规定数据集，batch_size，是否打乱
        self.data_loader=DataLoader(dataset_subset, batch_size=batch_size, shuffle=True)
        self.criterion = nn.CrossEntropyLoss()#设置客户端损失函数为交叉熵


    def set_model_parameters(self, state_dict):
        self.model.load_state_dict(state_dict)#接收服务器的参数并加载到客户端模型上

    def get_model_parameters(self):
        return self.model.state_dict()#返回客户端的模型参数

    def train_local(self, local_epoch, learning_rate, global_c):#客户端本地进行训练
        self.model.train()#切换本地模型为训练模式
        self.global_c=global_c

        w_old={name:param.clone() for name,param in self.model.named_parameters()}
        c_k_old={name:param.clone() for name,param in self.c_k.items()}

        optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)#使用随机梯度下降优化器

        for epoch in range(local_epoch):#开始训练
            for batch_idx, (data, target) in enumerate(self.data_loader):#从本地数据加载器中得到batchID，数据，标签
                data, target = data.to(device), target.to(device)#将得到的训练数据传到GPU上进行训练
                optimizer.zero_grad()#清楚旧的梯度
                output = self.model(data)#得到输出
                loss = self.criterion(output, target)#计算损失
                loss.backward()#反向传播，计算需要更新的地方

                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        param.grad.add_((self.global_c[name]-self.c_k[name])*learning_rate)

                optimizer.step()#更新参数

        delta_w={}
        delta_c_k={}

        for name, param in self.model.named_parameters():
            delta_w[name]=param.data-w_old[name]

            self.c_k[name]=c_k_old[name]-self.global_c[name]+(w_old[name]-param.data)/(learning_rate*local_epoch)
            delta_c_k[name]=self.c_k[name]-c_k_old[name]

        return self.get_model_parameters(), delta_c_k#返回训练后的模型参数

class Server:#定义服务器
    def __init__(self, test_dataset):
        self.global_model = SimpleCNN().to(device)
        self.test_loader=DataLoader(test_dataset, batch_size=128, shuffle=True)#测试数据集，batch_size可以适当大
        self.criterion = nn.CrossEntropyLoss()
        self.global_c={name:torch.zeros_like(param) for name,param in self.global_model.named_parameters()}
    def aggregate_models(self, client_state_dicts, c_k):
        if not client_state_dicts:
            print("客户端无更新")
            return
        aggregated_state_dicts=copy.deepcopy(self.global_model.state_dict())
        for key in aggregated_state_dicts:
            aggregated_state_dicts[key]=torch.zeros_like(aggregated_state_dicts[key])#将原来张量的数值全部置零，方便累加后取平均

        for client_sd in client_state_dicts:
            for key in aggregated_state_dicts:
                aggregated_state_dicts[key]+=client_sd[key]#将每个客户端的参数都累加到用于计算的副本上

        num_participanting_clients=len(client_state_dicts)#统计参与累加的客户端数量
        for key in aggregated_state_dicts:
            aggregated_state_dicts[key]/=num_participanting_clients#取平均

        self.global_model.load_state_dict(aggregated_state_dicts)#将平均后的参数加载到服务器模型上

        aggregated_c_k={name:torch.zeros_like(param) for name,param in self.global_model.named_parameters()}
        for delta_c_dict in c_k:
            for name, delta_c in delta_c_dict.items():
                aggregated_c_k[name] += delta_c

        for name in aggregated_c_k:
            self.global_c[name] += aggregated_c_k[name]/num_participanting_clients

        print("全局模型和全局c已更新")

    def evaluate_global_model(self):#进行模型评估
        self.global_model.eval()#设置服务器模型为评估模式
        test_loss=0
        correct=0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(device), target.to(device)
                output=self.global_model(data)
                test_loss += self.criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss/=len(self.test_loader)
        accuracy=100. *correct/len(self.test_loader.dataset)
        return test_loss, accuracy

def load_and_distribute_data(num_clients):
    print("正在加载MNIST数据集...")
    transform=transforms.Compose([
        transforms.ToTensor(),#转为张量
        transforms.Normalize((0.1307,), (0.3081,))#归一化
    ])

    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform)

    client_datasets=[]
    data_per_client=len(train_dataset)//num_clients
    indices=list(range(len(train_dataset)))
    random.shuffle(indices)

    for i in range(num_clients):
        start_idx=i*data_per_client
        end_idx=start_idx+data_per_client
        client_datasets.append(Subset(train_dataset, indices[start_idx:end_idx]))

    print(f"成功分配{len(train_dataset)}个训练样本给{num_clients}个客户端")
    print(f"每个客户端成功分配{data_per_client}个训练样本")
    return client_datasets, test_dataset

def run_fedAvg():
    client_datasets, test_dataset = load_and_distribute_data(clients_num)

    server=Server(test_dataset)
    print("服务端初始化完成")

    c_k_initial={name:torch.zeros_like(param) for name,param in server.global_model.named_parameters()}
    clients=[Client(i, client_datasets[i], copy.deepcopy(c_k_initial)) for i in range(clients_num)]
    print(f"创建{clients_num}个客户端。")

    print("开始联邦学习模拟")
    for round_num in range(1, num_communication_rounds+1):
        start_time = time.time()
        print(f"交流轮次{round_num}/{num_communication_rounds}")

        selected_clients=random.sample(clients, client_per_round)
        print(f"本回合选中以下客户端：{[c.client_id for c in selected_clients]}")

        global_model_params=server.global_model.state_dict()
        global_c=server.global_c

        client_updates=[]
        c_k_updates=[]
        for client in selected_clients:
            client.set_model_parameters(global_model_params)
            updated_params, c_k=client.train_local(local_epochs, learning_rate, global_c)
            client_updates.append(updated_params)
            c_k_updates.append(c_k)

        server.aggregate_models(client_updates, c_k_updates)

        loss, accuracy = server.evaluate_global_model()
        print(f"第{round_num}轮次，全局模型 - test_loss={loss:.4f} - accuracy={accuracy:.2f}%")
        print(f"第{round_num}轮次，用时 {time.time() - start_time:.2f}s")

    print("联邦学习模拟完成")
    final_loss , final_accuracy = server.evaluate_global_model()
    print(f"最终模型 - test_loss={final_loss:.4f} - accuracy={final_accuracy:.2f}%")

if __name__ == '__main__':
    run_fedAvg()