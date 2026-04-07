import torch
import numpy as np
from GOOD.data.good_datasets import good_motif, good_cmnist, good_zinc, good_sst2, good_hiv, good_pcba,good_bace,good_bbbp,good,bbbp,hiv,clintox,sider,tox

def dirichlet_partition_indices(y_train, num_clients, alpha, logger=None):
    """
    使用狄利克雷分布生成训练数据的分区索引
    
    参数:
        y_train: 训练数据标签
        num_clients: 要创建的客户端数量
        alpha: 狄利克雷分布的集中度参数
        logger: 日志对象
    
    返回:
        idx_batch: 每个客户端对应的数据索引列表
    """
    # 将张量转换为numpy数组，便于处理
    if isinstance(y_train, torch.Tensor):
        all_labels = y_train.cpu().numpy()
    else:
        all_labels = np.array(y_train)
    
    # 确定唯一标签数量
    unique_labels = np.unique(all_labels)
    K = len(unique_labels)
    N = len(all_labels)
    
    if logger:
        logger.info(f"训练数据集共有 {N} 个样本, {K} 个唯一标签")
    
    # 使用狄利克雷分布生成分区索引
    min_size = 0
    min_require_size = 20 # 每个客户端至少有10个样本，之前做了hiv写的600，20

    while min_size < min_require_size:
        idx_batch = [[] for _ in range(num_clients)]
        # 为每个标签分配数据
        for k in range(K):
            idx_k = np.where(all_labels == k)[0]
            np.random.shuffle(idx_k)
            
            # 使用狄利克雷分布生成每个客户端应分配到的该标签数据比例
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            
            # 确保大小相对均衡
            proportions = np.array([p * (len(idx_j) < N / num_clients) for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions / proportions.sum()
            
            # 计算累积比例并转为索引位置
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            
            # 分配数据
            idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
        
        # 检查最小大小
        min_size = min([len(idx_j) for idx_j in idx_batch])
    
    # 记录客户端标签分布（如果需要日志）
    if logger:
        client_label_stats = {}
        for client_id, indices in enumerate(idx_batch):
            client_labels = [all_labels[i] for i in indices]
            label_counts = {}
            for label in unique_labels:
                count = sum(1 for l in client_labels if l == label)
                label_counts[int(label)] = count
            client_label_stats[client_id] = label_counts
            
        logger.info("========== 狄利克雷分布划分后的标签分布 ==========")
        for client_id, label_counts in client_label_stats.items():
            total = sum(label_counts.values())
            distribution = {f"标签{label}": f"{count}/{total} ({count/total:.2%})" 
                          for label, count in label_counts.items()}
            logger.info(f"客户端 {client_id} 标签分布: {distribution}")
            logger.info(f"客户端 {client_id} 总样本数: {total}")
            logger.info("-" * 50)
        
    return idx_batch

def dirichlet_partition_indices_hiv(y_train, num_clients, alpha, logger=None):
    """
    使用狄利克雷分布生成训练数据的分区索引
    
    参数:
        y_train: 训练数据标签
        num_clients: 要创建的客户端数量
        alpha: 狄利克雷分布的集中度参数
        logger: 日志对象
    
    返回:
        idx_batch: 每个客户端对应的数据索引列表
    """
    # 将张量转换为numpy数组，便于处理
    if isinstance(y_train, torch.Tensor):
        all_labels = y_train.cpu().numpy()
    else:
        all_labels = np.array(y_train)
    
    # 确定唯一标签数量
    unique_labels = np.unique(all_labels)
    K = len(unique_labels)
    N = len(all_labels)
    
    if logger:
        logger.info(f"训练数据集共有 {N} 个样本, {K} 个唯一标签")
    
    # 使用狄利克雷分布生成分区索引
    min_size = 0
    min_require_size = 150 # 每个客户端至少有10个样本，之前做了hiv写的600

    while min_size < min_require_size:
        idx_batch = [[] for _ in range(num_clients)]
        # 为每个标签分配数据
        for k in range(K):
            idx_k = np.where(all_labels == k)[0]
            np.random.shuffle(idx_k)
            
            # 使用狄利克雷分布生成每个客户端应分配到的该标签数据比例
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            
            # 确保大小相对均衡
            proportions = np.array([p * (len(idx_j) < N / num_clients) for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions / proportions.sum()
            
            # 计算累积比例并转为索引位置
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            
            # 分配数据
            idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
        
        # 检查最小大小
        min_size = min([len(idx_j) for idx_j in idx_batch])
    
    # 记录客户端标签分布（如果需要日志）
    if logger:
        client_label_stats = {}
        for client_id, indices in enumerate(idx_batch):
            client_labels = [all_labels[i] for i in indices]
            label_counts = {}
            for label in unique_labels:
                count = sum(1 for l in client_labels if l == label)
                label_counts[int(label)] = count
            client_label_stats[client_id] = label_counts
            
        logger.info("========== 狄利克雷分布划分后的标签分布 ==========")
        for client_id, label_counts in client_label_stats.items():
            total = sum(label_counts.values())
            distribution = {f"标签{label}": f"{count}/{total} ({count/total:.2%})" 
                          for label, count in label_counts.items()}
            logger.info(f"客户端 {client_id} 标签分布: {distribution}")
            logger.info(f"客户端 {client_id} 总样本数: {total}")
            logger.info("-" * 50)
        
    return idx_batch

def load_data(dataset_name, data_path, domain, shift='covariate', small_scale=True):
    assert dataset_name in ['sst2', 'zinc', 'motif', 'cmnist','hiv','pcba','bace','bbbp']
    if dataset_name == 'sst2':
        assert domain == 'length'
        dataset, meta_info = good_sst2.GOODSST2.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'zinc':
        assert domain in ['scaffold']
        dataset, meta_info = good_zinc.GOODZINC.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'cmnist':
        assert domain in ['color']
        dataset, meta_info = good_cmnist.GOODCMNIST.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'hiv':
        assert domain in ['scaffold']
        dataset, meta_info = hiv.GOODHIV.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'pcba':
        assert domain in ['scaffold']
        dataset, meta_info = good_pcba.GOODPCBA.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'bace':
        assert domain in ['scaffold']
        dataset, meta_info = good.GOODBACE.load(data_path, domain=domain, shift=shift, generate=True,bace_data_root='/home/shb/FedVN-main/dataset/bace' )
    elif dataset_name == 'bbbp':
        assert domain in ['scaffold']
        dataset, meta_info = bbbp.GOODBBBP.load(data_path, domain=domain, shift=shift, generate=True)
    else:
        assert domain in ['basis', 'size']
        dataset, meta_info = good_motif.GOODMotif.load(data_path, domain=domain, shift=shift, generate=True)

    num_envs = meta_info['num_envs']

    train, val, test = dataset['train'], dataset['val'], dataset['test']

    dataset['train'].dataset_type = meta_info['dataset_type']

    if dataset_name == 'motif':
        partitions = []
        for env_id in range(num_envs):
            indices = torch.where(train.env_id == env_id)[0]
            partition = train[indices]
            partition.dataset_type = meta_info['dataset_type']
            partitions.append(partition)

        val.dataset_type = meta_info['dataset_type']
        partitions.append(val)
        test.dataset_type = meta_info['dataset_type']
        partitions.append(test)

    else:
        partitions = []
        for env_id in range(num_envs):
            indices = torch.where(train.env_id == env_id)[0]
            partition = train[indices]
            partition.dataset_type = meta_info['dataset_type']
            partitions.append(partition)

    return dataset, partitions


def load_data_dr_size(dataset_name, data_path, domain, shift='covariate', use_dirichlet=False, alpha=0.5, num_clients=None, train_ratio=0.8, logger=None):
    if dataset_name == 'bbbp':
        dataset, meta_info = bbbp.GOODBBBP.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'clintox':
        dataset, meta_info = clintox.GOODClinTox.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'sider':
        dataset, meta_info = sider.GOODSIDER.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'bace':
        dataset, meta_info = good.GOODBACE.load(data_path, domain=domain, shift=shift, generate=True)

    num_envs = meta_info['num_envs']
    train, val, test = dataset['train'], dataset['val'], dataset['test']
    dataset['train'].dataset_type = meta_info['dataset_type']

    # 存储所有抽取的原始索引和对应的size
    all_train_indices = []  
    all_sizes = []        # 存储分子大小而不是标签
    
    if logger:
        logger.info(f"开始从各环境抽取数据，使用每个环境的所有数据")
    
    for env_id in range(num_envs-1):
        env_indices = torch.where(train.env_id == env_id)[0].tolist()
        sampled_indices = env_indices
        
        # 收集索引和分子大小
        for idx in sampled_indices:
            all_train_indices.append(idx)
            data = train[idx]
            # 使用x的第一个维度作为分子大小（原子数量）
            molecule_size = data.x.size(0)
            all_sizes.append(molecule_size)
        
        if logger:
            logger.info(f"从环境{env_id}使用了所有{len(sampled_indices)}个样本")
    
    # 按环境划分训练/测试索引
    final_train_indices = []
    final_test_indices = []
    
    current_pos = 0
    for env_id in range(num_envs-1):
        env_indices = torch.where(train.env_id == env_id)[0].tolist()
        env_size = len(env_indices)
        
        num_train = int(env_size * train_ratio)
        
        env_train_indices = all_train_indices[current_pos:current_pos + num_train]
        env_test_indices = all_train_indices[current_pos + num_train:current_pos + env_size]
        
        final_train_indices.extend(env_train_indices)
        final_test_indices.extend(env_test_indices)
        
        current_pos += env_size
    
    if use_dirichlet and num_clients is not None:
        if logger:
            logger.info(f"使用狄利克雷分布(alpha={alpha})按分子大小划分为{num_clients}个客户端")
        
        # 将分子大小离散化为类别
        unique_sizes = sorted(list(set(all_sizes)))
        size_to_label = {size: i for i, size in enumerate(unique_sizes)}
        discretized_sizes = [size_to_label[size] for size in all_sizes]
        
        if logger:
            logger.info(f"分子大小范围: {min(all_sizes)}-{max(all_sizes)}")
            logger.info(f"离散化后的类别数: {len(unique_sizes)}")
        
        # 使用离散化后的size进行狄利克雷划分
        client_partition_indices = dirichlet_partition_indices(discretized_sizes, num_clients, alpha, logger)
        
        client_train_partitions = []
        client_test_partitions = []
        
        for client_id, partition_indices in enumerate(client_partition_indices):
            # 获取该客户端对应的原始索引
            all_idx_map = {i: idx for i, idx in enumerate(all_train_indices)}
            client_all_indices = [all_idx_map[idx] for idx in partition_indices]
            
            # 从客户端的所有数据中分别提取训练集和测试集
            client_train_indices = [idx for idx in client_all_indices if idx in final_train_indices]
            client_test_indices = [idx for idx in client_all_indices if idx in final_test_indices]
            
            # 使用索引创建分区
            train_partition = train[client_train_indices]
            test_partition = train[client_test_indices]
            
            # 设置必要的属性
            train_partition.dataset_type = meta_info['dataset_type']
            test_partition.dataset_type = meta_info['dataset_type']
            
            client_train_partitions.append(train_partition)
            client_test_partitions.append(test_partition)
            
            if logger:
                client_sizes = [all_sizes[i] for i, idx in enumerate(all_train_indices) if idx in client_train_indices]
                logger.info(f"客户端{client_id}:")
                logger.info(f"  训练数据: {len(client_train_indices)}个")
                logger.info(f"  测试数据: {len(client_test_indices)}个")
                logger.info(f"  分子大小范围: {min(client_sizes)}-{max(client_sizes)}")
                logger.info(f"  平均分子大小: {sum(client_sizes)/len(client_sizes):.2f}")
        
        return dataset, client_train_partitions, client_test_partitions

def load_data_dr_hiv_size(dataset_name, data_path, domain, shift='covariate', use_dirichlet=False, alpha=0.5, num_clients=None, num_samples=1000, train_ratio=0.8, logger=None):
    assert dataset_name == 'hiv' and domain == 'scaffold'
    dataset, meta_info = hiv.GOODHIV.load(data_path, domain=domain, shift=shift, generate=True)

    num_envs = meta_info['num_envs']
    train, val, test = dataset['train'], dataset['val'], dataset['test']
    dataset['train'].dataset_type = meta_info['dataset_type']

    # 存储所有抽取的原始索引和对应的size
    all_indices = []  
    all_sizes = []        # 存储分子大小而不是标签
    
    if logger:
        logger.info(f"开始从各环境抽取数据，每个环境抽取{num_samples}个样本")
    
    # 从训练数据集的所有环境抽取数据
    for env_id in range(num_envs-1):
        # 获取该环境的所有数据索引
        env_indices = torch.where(train.env_id == env_id)[0].tolist()
        
        # 如果该环境的数据不足num_samples个，则使用所有数据
        if len(env_indices) <= num_samples:
            if logger:
                logger.info(f"环境{env_id}的数据只有{len(env_indices)}个，少于需要的{num_samples}个")
            sampled_indices = env_indices
        else:
            # 随机打乱索引
            np.random.shuffle(env_indices)
            # 抽取num_samples个样本
            sampled_indices = env_indices[:num_samples]
        
        # 收集索引和分子大小
        for idx in sampled_indices:
            all_indices.append(idx)
            data = train[idx]
            # 使用x的第一个维度作为分子大小（原子数量）
            molecule_size = data.x.size(0)
            all_sizes.append(molecule_size)
        
        if logger:
            logger.info(f"从环境{env_id}抽取了{len(sampled_indices)}个样本")
    
    # 按每num_samples个数据划分训练/测试索引
    final_train_indices = []
    final_test_indices = []
    
    # 计算总组数和每组数据量
    total_samples = len(all_indices)
    group_size = num_samples
    num_complete_groups = total_samples // group_size
    remainder = total_samples % group_size
    
    # 处理完整的组
    for g in range(num_complete_groups):
        start_idx = g * group_size
        end_idx = (g + 1) * group_size
        num_train = int(group_size * train_ratio)
        group_indices = all_indices[start_idx:end_idx]
        final_train_indices.extend(group_indices[:num_train])
        final_test_indices.extend(group_indices[num_train:])
    
    # 处理剩余的样本
    if remainder > 0:
        start_idx = num_complete_groups * group_size
        end_idx = total_samples
        num_train = int(remainder * train_ratio)
        remainder_indices = all_indices[start_idx:end_idx]
        final_train_indices.extend(remainder_indices[:num_train])
        final_test_indices.extend(remainder_indices[num_train:])
    
    if use_dirichlet and num_clients is not None:
        if logger:
            logger.info(f"使用狄利克雷分布(alpha={alpha})按分子大小划分为{num_clients}个客户端")
        
        # 将分子大小离散化为类别
        unique_sizes = sorted(list(set(all_sizes)))
        size_to_label = {size: i for i, size in enumerate(unique_sizes)}
        discretized_sizes = [size_to_label[size] for size in all_sizes]
        
        if logger:
            logger.info(f"分子大小范围: {min(all_sizes)}-{max(all_sizes)}")
            logger.info(f"离散化后的类别数: {len(unique_sizes)}")
        
        # 使用离散化后的size进行狄利克雷划分
        client_partition_indices = dirichlet_partition_indices(discretized_sizes, num_clients, alpha, logger)
        
        client_train_partitions = []
        client_test_partitions = []
        
        for client_id, partition_indices in enumerate(client_partition_indices):
            # 获取该客户端对应的所有原始索引
            all_idx_map = {i: idx for i, idx in enumerate(all_indices)}
            client_all_indices = [all_idx_map[idx] for idx in partition_indices]
            
            # 从客户端的所有数据中分别提取训练集和测试集
            client_train_indices = [idx for idx in client_all_indices if idx in final_train_indices]
            client_test_indices = [idx for idx in client_all_indices if idx in final_test_indices]
            
            # 使用索引创建分区
            train_partition = train[client_train_indices]
            test_partition = train[client_test_indices]
            
            # 设置必要的属性
            train_partition.dataset_type = meta_info['dataset_type']
            test_partition.dataset_type = meta_info['dataset_type']
            
            client_train_partitions.append(train_partition)
            client_test_partitions.append(test_partition)
            
            if logger:
                client_sizes = [all_sizes[i] for i, idx in enumerate(all_indices) if idx in client_train_indices]
                logger.info(f"客户端{client_id}:")
                logger.info(f"  训练数据: {len(client_train_indices)}个")
                logger.info(f"  测试数据: {len(client_test_indices)}个")
                logger.info(f"  分子大小范围: {min(client_sizes)}-{max(client_sizes)}")
                logger.info(f"  平均分子大小: {sum(client_sizes)/len(client_sizes):.2f}")
        
        return dataset, client_train_partitions, client_test_partitions

def load_data_dr_bbbp_seen(dataset_name, data_path, domain, shift='covariate', use_dirichlet=False, alpha=0.5, num_clients=None, train_ratio=0.8, logger=None):
    if dataset_name == 'bbbp':
        dataset, meta_info = bbbp.GOODBBBP.load(data_path, domain=domain, shift=shift, generate=True)
    elif dataset_name == 'bace':
        dataset, meta_info = good.GOODBACE.load(data_path, domain=domain, shift=shift, generate=True)
    num_envs = meta_info['num_envs']
    train, val, test = dataset['train'], dataset['val'], dataset['test']
    dataset['train'].dataset_type = meta_info['dataset_type']

    # 存储所有抽取的原始索引和对应的标签
    all_indices = []  # 存储所有数据的索引
    all_labels = []   # 存储所有数据的标签
    # 按环境划分训练/测试索引
    final_train_indices = []
    final_test_indices = []
    
    if logger:
        logger.info(f"开始从各环境抽取数据，使用每个环境的所有数据")
    
    for env_id in range(num_envs-1):
        # 获取该环境的所有数据索引
        env_indices = torch.where(train.env_id == env_id)[0].tolist()
        # 计算该环境内训练数据的数量
        num_train = int(len(env_indices) * train_ratio)
        # 划分训练集和测试集
        env_train_indices = env_indices[:num_train]
        env_test_indices = env_indices[num_train:]
        # 添加到最终的索引列表
        final_train_indices.extend(env_train_indices)
        final_test_indices.extend(env_test_indices)
        sampled_indices = env_indices
        
        # 收集所有数据的索引和标签
        for idx in sampled_indices:
            all_indices.append(idx)
            data = train[idx] 
            # 提取标签
            if hasattr(data, 'y'):
                if data.y.dim() > 1 and data.y.shape[1] > 1:
                    label = data.y.argmax(dim=1).item()
                else:
                    label = int(data.y.item()) if data.y.numel() == 1 else int(data.y[0].item())
                all_labels.append(label)
        
        if logger:
            logger.info(f"环境{env_id}: 总数据 {len(env_indices)}，"
                       f"训练集 {len(env_train_indices)}，"
                       f"测试集 {len(env_test_indices)}")
    
    if use_dirichlet and num_clients is not None:
        if logger:
            logger.info(f"使用狄利克雷分布(alpha={alpha})对所有数据进行划分为{num_clients}个客户端")
                # 找出测试集中标签为0的数据索引
        test_label0_indices = []  # 存储测试集中标签为0的数据索引
        test_label0_positions = []  # 存储这些索引在final_test_indices中的位置
        # 存储标签1的测试数据
        test_label1_indices = []  # 存储测试集中标签为1的数据索引
        test_label1_positions = []  # 存储这些索引在final_test_indices中的位置
        remaining_test_indices = []  # 存储剩余的测试集索引
        
        # 遍历测试集，分别收集标签0和标签1的数据
        for i, idx in enumerate(final_test_indices):
            data = train[idx]
            if hasattr(data, 'y'):
                label = int(data.y.item()) if data.y.numel() == 1 else int(data.y[0].item())
                if label == 0:
                    test_label0_indices.append(idx)
                    test_label0_positions.append(i)
                elif label == 1:
                    test_label1_indices.append(idx)
                    test_label1_positions.append(i)
                else:
                    remaining_test_indices.append(idx)

        # 检查标签0和标签1的数据是否足够
        if len(test_label0_indices) < num_clients or len(test_label1_indices) < num_clients:
            if logger:
                logger.warning(f"标签0的测试数据不足！(只有{len(test_label0_indices)}个，需要{num_clients}个)")
                logger.warning(f"标签1的测试数据不足！(只有{len(test_label1_indices)}个，需要{num_clients}个)")
        else:
            # 为每个客户端预分配一个标签0和一个标签1的测试数据
            pre_allocated_indices = test_label0_indices[:num_clients] + test_label1_indices[:num_clients]
            
            # 更新final_test_indices，移除已预分配的数据
            remaining_test_indices.extend(test_label0_indices[num_clients:])
            remaining_test_indices.extend(test_label1_indices[num_clients:])
            final_test_indices = remaining_test_indices

            # 更新all_indices和all_labels，移除已预分配的数据
            pre_allocated_dict = {idx: i for i, idx in enumerate(pre_allocated_indices)}
            new_all_indices = []
            new_all_labels = []
            
            for i, idx in enumerate(all_indices):
                if idx not in pre_allocated_dict:
                    new_all_indices.append(idx)
                    new_all_labels.append(all_labels[i])

            if logger:
                logger.info(f"成功为每个客户端预分配了一个标签0和一个标签1的测试数据")
                logger.info(f"预分配的测试数据数量: {len(pre_allocated_indices)}")
                logger.info(f"剩余用于狄利克雷划分的数据数量: {len(new_all_indices)}")
                logger.info(f"使用狄利克雷分布(alpha={alpha})对剩余数据进行划分为{num_clients}个客户端")
        # 对所有数据进行狄利克雷划分
        client_partition_indices = dirichlet_partition_indices(new_all_labels, num_clients, alpha, logger)
        
        client_train_partitions = []
        client_test_partitions = []
        # pre_allocated_test_indices = {i: [idx] for i, idx in enumerate(pre_allocated_indices)}
        # 修改预分配测试索引的创建方式
        pre_allocated_test_indices = {}
        for i in range(num_clients):
            # 每个客户端获取两个预分配的测试样本（一个标签0，一个标签1）
            pre_allocated_test_indices[i] = [test_label0_indices[i], test_label1_indices[i]]
        for client_id, partition_indices in enumerate(client_partition_indices):
            # 获取该客户端对应的所有原始索引
            all_idx_map = {i: idx for i, idx in enumerate(new_all_indices)}
            client_all_indices = [all_idx_map[idx] for idx in partition_indices]
            
            # 从客户端的所有数据中分别提取训练集和测试集
            client_train_indices = [idx for idx in client_all_indices if idx in final_train_indices]
            client_test_from_remaining = [idx for idx in client_all_indices if idx in final_test_indices]
            
            # 合并预分配的测试数据和剩余的测试数据
            client_test_indices = pre_allocated_test_indices[client_id] + client_test_from_remaining
            
            # 使用索引创建分区
            train_partition = train[client_train_indices]
            test_partition = train[client_test_indices]
            
            # 设置必要的属性
            train_partition.dataset_type = meta_info['dataset_type']
            test_partition.dataset_type = meta_info['dataset_type']
            
            client_train_partitions.append(train_partition)
            client_test_partitions.append(test_partition)
            
            if logger:
                logger.info(f"客户端{client_id}:")
                logger.info(f"  训练数据: {len(client_train_indices)}个")
                logger.info(f"  测试数据: {len(client_test_indices)}个")
        
        return dataset, client_train_partitions, client_test_partitions

def load_data_dr_hiv_leave_seen(dataset_name, data_path, domain, shift='covariate', use_dirichlet=False, alpha=0.5, num_clients=None, num_samples=1000, train_ratio=0.8, logger=None):
    assert dataset_name == 'hiv' and domain == 'scaffold'
    dataset, meta_info = hiv.GOODHIV.load(data_path, domain=domain, shift=shift, generate=True)

    num_envs = meta_info['num_envs']
    train, val, test = dataset['train'], dataset['val'], dataset['test']
    dataset['train'].dataset_type = meta_info['dataset_type']

    # 存储所有抽取的原始索引和对应的标签
    all_indices = []  # 存储所有数据的索引
    all_labels = []   # 存储所有数据的标签
    # 按环境划分训练/测试索引
    final_train_indices = []
    final_test_indices = []
    
    if logger:
        logger.info(f"开始从各环境抽取数据，每个环境抽取{num_samples}个样本")
    
    for env_id in range(num_envs-1):
        # 获取该环境的所有数据索引
        env_indices = torch.where(train.env_id == env_id)[0].tolist()
        
        # 如果该环境的数据不足num_samples个，则使用所有数据
        if len(env_indices) <= num_samples:
            if logger:
                logger.info(f"环境{env_id}的数据只有{len(env_indices)}个，少于需要的{num_samples}个")
            sampled_indices = env_indices
        else:
            # 随机打乱索引
            np.random.shuffle(env_indices)
            # 抽取num_samples个样本
            sampled_indices = env_indices[:num_samples]
            
        # 计算该环境内训练数据的数量
        num_train = int(len(sampled_indices) * train_ratio)
        # 划分训练集和测试集
        env_train_indices = sampled_indices[:num_train]
        env_test_indices = sampled_indices[num_train:]
        # 添加到最终的索引列表
        final_train_indices.extend(env_train_indices)
        final_test_indices.extend(env_test_indices)
        
        # 收集所有数据的索引和标签
        for idx in sampled_indices:
            all_indices.append(idx)
            data = train[idx]
            
            # 提取标签
            if hasattr(data, 'y'):
                if data.y.dim() > 1 and data.y.shape[1] > 1:
                    label = data.y.argmax(dim=1).item()
                else:
                    label = int(data.y.item()) if data.y.numel() == 1 else int(data.y[0].item())
                all_labels.append(label)
        
        if logger:
            logger.info(f"环境{env_id}: 总数据 {len(sampled_indices)}，"
                       f"训练集 {len(env_train_indices)}，"
                       f"测试集 {len(env_test_indices)}")
    
    if use_dirichlet and num_clients is not None:
        if logger:
            logger.info(f"使用狄利克雷分布(alpha={alpha})对所有数据进行划分为{num_clients}个客户端")

        test_label0_indices = []  # 存储测试集中标签为0的数据索引
        test_label0_positions = []  # 存储这些索引在final_test_indices中的位置
        # 存储标签1的测试数据
        test_label1_indices = []  # 存储测试集中标签为1的数据索引
        test_label1_positions = []  # 存储这些索引在final_test_indices中的位置
        remaining_test_indices = []  # 存储剩余的测试集索引
        
        # 遍历测试集，分别收集标签0和标签1的数据
        for i, idx in enumerate(final_test_indices):
            data = train[idx]
            if hasattr(data, 'y'):
                label = int(data.y.item()) if data.y.numel() == 1 else int(data.y[0].item())
                if label == 0:
                    test_label0_indices.append(idx)
                    test_label0_positions.append(i)
                elif label == 1:
                    test_label1_indices.append(idx)
                    test_label1_positions.append(i)
                else:
                    remaining_test_indices.append(idx)

        # 检查标签0和标签1的数据是否足够
        if len(test_label0_indices) < num_clients or len(test_label1_indices) < num_clients:
            if logger:
                logger.warning(f"标签0的测试数据不足！(只有{len(test_label0_indices)}个，需要{num_clients}个)")
                logger.warning(f"标签1的测试数据不足！(只有{len(test_label1_indices)}个，需要{num_clients}个)")
        else:
            # 为每个客户端预分配一个标签0和一个标签1的测试数据
            pre_allocated_indices = test_label0_indices[:num_clients] + test_label1_indices[:num_clients]
            
            # 更新final_test_indices，移除已预分配的数据
            remaining_test_indices.extend(test_label0_indices[num_clients:])
            remaining_test_indices.extend(test_label1_indices[num_clients:])
            final_test_indices = remaining_test_indices

            # 更新all_indices和all_labels，移除已预分配的数据
            pre_allocated_dict = {idx: i for i, idx in enumerate(pre_allocated_indices)}
            new_all_indices = []
            new_all_labels = []
            
            for i, idx in enumerate(all_indices):
                if idx not in pre_allocated_dict:
                    new_all_indices.append(idx)
                    new_all_labels.append(all_labels[i])

            if logger:
                logger.info(f"成功为每个客户端预分配了一个标签0和一个标签1的测试数据")
                logger.info(f"预分配的测试数据数量: {len(pre_allocated_indices)}")
                logger.info(f"剩余用于狄利克雷划分的数据数量: {len(new_all_indices)}")
                logger.info(f"使用狄利克雷分布(alpha={alpha})对剩余数据进行划分为{num_clients}个客户端")
        # 对所有数据进行狄利克雷划分
        client_partition_indices = dirichlet_partition_indices_hiv(new_all_labels, num_clients, alpha, logger)
        
        client_train_partitions = []
        client_test_partitions = []
        pre_allocated_test_indices = {}
        for i in range(num_clients):
            # 每个客户端获取两个预分配的测试样本（一个标签0，一个标签1）
            pre_allocated_test_indices[i] = [test_label0_indices[i], test_label1_indices[i]]

        for client_id, partition_indices in enumerate(client_partition_indices):
            
            # 获取该客户端对应的所有原始索引
            all_idx_map = {i: idx for i, idx in enumerate(new_all_indices)}
            client_all_indices = [all_idx_map[idx] for idx in partition_indices]
            
            # 从客户端的所有数据中分别提取训练集和测试集
            client_train_indices = [idx for idx in client_all_indices if idx in final_train_indices]
            client_test_from_remaining = [idx for idx in client_all_indices if idx in final_test_indices]
            
            # 合并预分配的测试数据和剩余的测试数据
            client_test_indices = pre_allocated_test_indices[client_id] + client_test_from_remaining
            
            # 使用索引创建分区
            train_partition = train[client_train_indices]
            test_partition = train[client_test_indices]
            
            # 设置必要的属性
            train_partition.dataset_type = meta_info['dataset_type']
            test_partition.dataset_type = meta_info['dataset_type']
            
            client_train_partitions.append(train_partition)
            client_test_partitions.append(test_partition)
            
            if logger:
                logger.info(f"客户端{client_id}:")
                logger.info(f"  训练数据: {len(client_train_indices)}个")
                logger.info(f"  测试数据: {len(client_test_indices)}个")
        
        return dataset, client_train_partitions, client_test_partitions


if __name__ == '__main__':
    shift = 'covariate'
    data_path = './data/'
    dataset, partitions = load_data(dataset_name='motif', data_path=data_path, domain='size')
