import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import random
import copy
import time
from collections import defaultdict

# 检测是否有GPU，并使用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

clients_num = 10  # 用户端数量为10
client_per_round = 3  # 每次聚合取3个客户端
num_communication_rounds = 10  # 一共聚合10次
local_epochs = 1  # 客户端本地训练一个epoch
learning_rate = 0.001  # 判别模型学习率为0.001
batch_size = 32  # 一个batch32条数据

# FedGen 特有参数
latent_dim = 64  # CVAE 潜在空间的维度
gm_lr = 0.001  # 生成模型学习率
gm_epochs = 5  # 每轮通信服务器训练生成模型的epoch数
synthetic_data_ratio = 0.5  # 合成数据在客户端本地训练损失中的权重 (lambda)
num_synthetic_samples_per_batch = 32  # 客户端每次生成多少合成样本

# 用于服务器训练CVAE的公共数据集大小
# 实际FedGen可能通过客户端上传特征来训练GM，这里简化为服务器有少量公共数据
public_dataset_size = 1000

SEED = 66  # 设置随机数种子为66
torch.manual_seed(SEED)  # 为pytorch在CPU设置随机数种子
np.random.seed(SEED)  # 为np设置随机数种子
random.seed(SEED)  # 为random设置随机数种子
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)  # 为pytorch在GPU设置随机数种子
    torch.backends.cudnn.deterministic = True  # 确保复现
    torch.backends.cudnn.benchmark = False  # 确保复现


# 判别模型 (Discriminative Model) - 保持不变
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(16 * 14 * 14, 128)
        self.relu2 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = x.view(-1, 16 * 14 * 14)
        x = self.fc1(x)
        x = self.relu2(x)
        x = self.fc2(x)
        return x


# 生成模型 (Generative Model) - CVAE
class Encoder(nn.Module):
    def __init__(self, latent_dim, num_classes=10):
        super(Encoder, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)  # 14x14
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 7x7
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        # 类别嵌入，用于条件生成
        self.label_embedding = nn.Embedding(num_classes, num_classes)

    def forward(self, x, labels):
        # 图像和标签嵌入拼接
        # 简单拼接：将标签嵌入扩展到图像的维度，然后与图像通道拼接
        # 更常见的做法是让标签嵌入影响FC层或Conv层
        # 这里我们先不直接拼接，而是让标签作为条件影响FC层

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(-1, 64 * 7 * 7)

        # 将标签嵌入信息加入到特征中
        # 简单方法：将标签嵌入加到展平后的特征上 (需要维度匹配)
        # 例如，如果latent_dim = 64，label_embedding = 10
        # 可以在fc_mu和fc_logvar之前，将x和label_embedding的输出拼接或相加
        # 这里我们选择将标签嵌入作为独立的输入，在Decoder中处理

        mu = self.fc_mu(x)
        log_var = self.fc_logvar(x)
        return mu, log_var


class Decoder(nn.Module):
    def __init__(self, latent_dim, num_classes=10):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(latent_dim + num_classes, 64 * 7 * 7)  # 潜在向量 + 类别嵌入
        self.deconv1 = nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1)  # 14x14
        self.deconv2 = nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1)  # 28x28

        self.label_embedding = nn.Embedding(num_classes, num_classes)

    def forward(self, z, labels):
        # 将潜在向量和类别嵌入拼接
        labels_one_hot = F.one_hot(labels, num_classes=10).float()
        z = torch.cat([z, labels_one_hot], dim=1)

        x = F.relu(self.fc(z))
        x = x.view(-1, 64, 7, 7)
        x = F.relu(self.deconv1(x))
        x = torch.sigmoid(self.deconv2(x))  # 输出图像像素值在0-1之间
        return x


class CVAE(nn.Module):
    def __init__(self, latent_dim, num_classes=10):
        super(CVAE, self).__init__()
        self.encoder = Encoder(latent_dim, num_classes)
        self.decoder = Decoder(latent_dim, num_classes)
        self.latent_dim = latent_dim

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, labels):
        mu, log_var = self.encoder(x, labels)
        z = self.reparameterize(mu, log_var)
        return self.decoder(z, labels), mu, log_var

    def generate(self, z, labels):
        return self.decoder(z, labels)


# VAE 损失函数
def vae_loss_function(recon_x, x, mu, log_var):
    # 重建损失 (Binary Cross Entropy for MNIST)
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    # KL 散度损失
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return BCE + KLD


class Client:
    def __init__(self, client_id, dataset_subset):
        self.client_id = client_id
        self.model = SimpleCNN().to(device)
        self.data_loader = DataLoader(dataset_subset, batch_size=batch_size, shuffle=True)
        self.criterion = nn.CrossEntropyLoss()
        self.decoder = None  # 客户端将接收服务器的 Decoder

    def set_model_parameters(self, state_dict, decoder_state_dict=None):
        self.model.load_state_dict(state_dict)
        if decoder_state_dict:
            # 客户端只接收 Decoder 部分
            if self.decoder is None:  # 第一次接收时创建 Decoder 实例
                self.decoder = Decoder(latent_dim=latent_dim).to(device)
            self.decoder.load_state_dict(decoder_state_dict)
            self.decoder.eval()  # 生成模型在客户端只用于生成，不训练

    def get_model_parameters(self):
        return self.model.state_dict()

    def train_local(self, local_epoch, learning_rate):
        self.model.train()
        optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)

        for epoch in range(local_epoch):
            for batch_idx, (data, target) in enumerate(self.data_loader):
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()

                # 1. 本地数据损失
                output_local = self.model(data)
                loss_local = self.criterion(output_local, target)

                # 2. 合成数据损失 (如果 Decoder 可用)
                loss_synthetic = 0
                if self.decoder:
                    # 生成合成数据
                    z = torch.randn(num_synthetic_samples_per_batch, latent_dim).to(device)  # 随机噪声
                    # 随机生成目标标签
                    synthetic_labels = torch.randint(0, 10, (num_synthetic_samples_per_batch,)).to(device)

                    with torch.no_grad():  # 生成过程不计算梯度
                        synthetic_data = self.decoder.generate(z, synthetic_labels)

                    output_synthetic = self.model(synthetic_data)
                    loss_synthetic = self.criterion(output_synthetic, synthetic_labels)

                # 总损失 = 本地数据损失 + lambda * 合成数据损失
                total_loss = loss_local + synthetic_data_ratio * loss_synthetic

                total_loss.backward()
                optimizer.step()

        return self.get_model_parameters()


class Server:
    def __init__(self, test_dataset, public_dataset):
        self.global_model = SimpleCNN().to(device)
        self.test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
        self.criterion = nn.CrossEntropyLoss()

        # FedGen 特有部分：生成模型
        self.cvae = CVAE(latent_dim=latent_dim).to(device)
        self.gm_optimizer = optim.Adam(self.cvae.parameters(), lr=gm_lr)
        self.public_data_loader = DataLoader(public_dataset, batch_size=batch_size, shuffle=True)

    def aggregate_models(self, client_state_dicts):
        if not client_state_dicts:
            print("客户端无更新")
            return
        aggregated_state_dicts = copy.deepcopy(self.global_model.state_dict())
        for key in aggregated_state_dicts:
            aggregated_state_dicts[key] = torch.zeros_like(aggregated_state_dicts[key])

        for client_sd in client_state_dicts:
            for key in aggregated_state_dicts:
                aggregated_state_dicts[key] += client_sd[key]

        num_participanting_clients = len(client_state_dicts)
        for key in aggregated_state_dicts:
            aggregated_state_dicts[key] /= num_participanting_clients

        self.global_model.load_state_dict(aggregated_state_dicts)

    def train_generative_model(self):
        """
        在服务器端训练生成模型 (CVAE)。
        这里使用一个小的公共数据集来模拟学习全局数据分布。
        """
        self.cvae.train()
        print("    开始训练生成模型 (CVAE)...")
        for epoch in range(gm_epochs):
            gm_loss_sum = 0
            for batch_idx, (data, target) in enumerate(self.public_data_loader):
                data, target = data.to(device), target.to(device)

                self.gm_optimizer.zero_grad()

                recon_batch, mu, log_var = self.cvae(data, target)
                loss = vae_loss_function(recon_batch, data, mu, log_var)

                loss.backward()
                self.gm_optimizer.step()
                gm_loss_sum += loss.item()
            # print(f"    CVAE Epoch {epoch+1}, Loss: {gm_loss_sum / len(self.public_data_loader.dataset):.4f}")
        print("    生成模型训练完成。")

    def get_decoder_parameters(self):
        return self.cvae.decoder.state_dict()

    def evaluate_global_model(self):
        self.global_model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(device), target.to(device)
                output = self.global_model(data)
                test_loss += self.criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(self.test_loader)
        accuracy = 100. * correct / len(self.test_loader.dataset)
        return test_loss, accuracy


def load_and_distribute_non_iid_data(num_clients, num_classes_per_client=2):
    """
    加载MNIST数据集并以非IID方式（标签分布偏差）分配给客户端。
    同时从训练集创建公共数据集。
    """
    print("正在加载MNIST数据集...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform)

    # 准备非IID数据分配
    label_indices = defaultdict(list)
    for i, (_, label) in enumerate(train_dataset):
        label_indices[label].append(i)

    client_data_indices = [[] for _ in range(num_clients)]

    # 简单非IID分配策略：每个客户端主要负责 num_classes_per_client 个类别
    num_classes = 10

    # 首先为每个客户端分配其主要类别的数据
    for i in range(num_clients):
        main_classes = [(i * num_classes_per_client + j) % num_classes for j in range(num_classes_per_client)]
        # 将这些主要类别的所有数据分配给当前客户端
        for cls in main_classes:
            client_data_indices[i].extend(label_indices[cls])
            label_indices[cls] = []  # 清空已分配的类别索引

    # 将剩余的（未完全分配的）数据随机分配给客户端，确保所有数据都被使用
    remaining_indices = []
    for cls in range(num_classes):
        remaining_indices.extend(label_indices[cls])
    random.shuffle(remaining_indices)

    for i, idx in enumerate(remaining_indices):
        client_data_indices[i % num_clients].append(idx)

    client_datasets = [Subset(train_dataset, indices) for indices in client_data_indices]

    print(f"成功分配{len(train_dataset)}个训练样本给{num_clients}个客户端 (非IID)")
    for i, client_subset in enumerate(client_datasets):
        subset_labels = [train_dataset[j][1] for j in client_subset.indices]
        label_counts = torch.bincount(torch.tensor(subset_labels), minlength=10)
        print(f"  客户端 {i} 数据量: {len(client_subset)}, 标签分布: {label_counts.tolist()}")

    # 从训练集中抽取一部分作为公共数据集，用于服务器训练CVAE
    # 确保公共数据集是IID且平衡的
    public_indices = []
    # 尝试从每个类别中抽取相同数量的样本
    samples_per_class = public_dataset_size // num_classes
    for cls in range(num_classes):
        # 确保不超出实际可用样本数
        actual_samples = min(samples_per_class, len(label_indices[cls]))
        # 如果原始label_indices[cls]已经被清空，需要重新构建一个临时的
        if not label_indices[cls]:  # 如果在上面分配时被清空了，重新从完整数据集中获取
            temp_indices = [i for i, (_, label) in enumerate(train_dataset) if label == cls]
            public_indices.extend(random.sample(temp_indices, actual_samples))
        else:
            public_indices.extend(random.sample(label_indices[cls], actual_samples))

    # 如果 public_dataset_size 不能被 num_classes 整除，补充剩余的
    if len(public_indices) < public_dataset_size:
        all_train_indices = list(range(len(train_dataset)))
        remaining_to_add = public_dataset_size - len(public_indices)

        # 排除已经分配给客户端的索引和已经添加到public_indices的索引
        used_indices = set()
        for client_idx_list in client_data_indices:
            used_indices.update(client_idx_list)
        used_indices.update(public_indices)

        available_for_public = [idx for idx in all_train_indices if idx not in used_indices]
        public_indices.extend(random.sample(available_for_public, min(remaining_to_add, len(available_for_public))))

    public_dataset = Subset(train_dataset, public_indices)
    print(f"创建了包含 {len(public_dataset)} 个样本的公共数据集 (用于服务器训练CVAE)。")

    return client_datasets, test_dataset, public_dataset


def run_fedGen():
    client_datasets, test_dataset, public_dataset = \
        load_and_distribute_non_iid_data(clients_num)

    clients = [Client(i, client_datasets[i]) for i in range(clients_num)]
    print(f"创建{clients_num}个客户端。")

    server = Server(test_dataset, public_dataset)
    print("服务端初始化完成 (FedGen 模式)")

    print("开始联邦学习模拟 (FedGen)")
    for round_num in range(1, num_communication_rounds + 1):
        start_time = time.time()
        print(f"\n--- 交流轮次 {round_num}/{num_communication_rounds} ---")

        # FedGen 核心步骤：服务器训练生成模型
        server.train_generative_model()
        decoder_params = server.get_decoder_parameters()  # 获取Decoder参数下发给客户端

        selected_clients = random.sample(clients, client_per_round)
        print(f"本回合选中以下客户端：{[c.client_id for c in selected_clients]}")

        global_model_params = server.global_model.state_dict()

        client_updates = []
        for client in selected_clients:
            # 客户端接收全局模型参数和生成模型Decoder参数
            client.set_model_parameters(global_model_params, decoder_params)
            updated_params = client.train_local(local_epochs, learning_rate)
            client_updates.append(updated_params)

        server.aggregate_models(client_updates)

        loss, accuracy = server.evaluate_global_model()
        print(f"第{round_num}轮次，全局模型 - test_loss={loss:.4f} - accuracy={accuracy:.2f}%")
        print(f"第{round_num}轮次，用时 {time.time() - start_time:.2f}s")

    print("\n联邦学习模拟完成 (FedGen)")
    final_loss, final_accuracy = server.evaluate_global_model()
    print(f"最终模型 - test_loss={final_loss:.4f} - accuracy={final_accuracy:.2f}%")


if __name__ == '__main__':
    run_fedGen()

