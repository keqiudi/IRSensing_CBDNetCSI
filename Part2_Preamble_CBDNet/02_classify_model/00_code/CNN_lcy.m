%动作分类模型（目前主要看KNN）

clear; clc; % 运行结束后，在工作区查看准确度：accuracy，accuracy_knn，accuracy_svm，accuracy_tree

%% 参数设置
name='2dB_raw'; % 文件夹名字，下面加载训练集和测试集的路径名也要根据实际情况修改
carrier_num=30; % 子载波数量
class_num=7; % 类别数量
Num_Model=10; % 重复次数越多运算越久，但是越准确（因为是取均值）

if carrier_num==30 % 根据子载波数量自行修改网络参数（经验值）
    len=500;
    chl=16;
    C1=[2 2]; 
    P1=[4 2];S1=P1;
    C2=[2 1];
    P2=[2 1];S2=P2;
    C3=[2 1]; 
    P3=[2 1];S3=P3;
end
%% 加载训练集和测试
Train = imageDatastore(['E:\kqd\科研\Base\CSI_Denoising\02_classify_model\03_png_30sub\' name '\train'], ...
    'IncludeSubfolders',true,'LabelSource','foldernames');
Test = imageDatastore(['E:\kqd\科研\Base\CSI_Denoising\02_classify_model\03_png_30sub\' name '\test'], ...
    'IncludeSubfolders',true,'LabelSource','foldernames');

%% 构建输入网络
lgraph = layerGraph();

% 添加层 将网络添加到层次图中
tempLayers = [
    imageInputLayer([len carrier_num 3],"Name","CSI图像输入")
    convolution2dLayer(C1,chl,"Name","conv")
    reluLayer("Name","relu")
    maxPooling2dLayer(P1,"Name","maxpool","Stride",S1)
    convolution2dLayer(C2,chl*2,"Name","conv_2")
    reluLayer("Name","relu_2")
    maxPooling2dLayer(P2,"Name","maxpool_2","Stride",S2)
    convolution2dLayer(C3,chl*4,"Name","conv_4")
    reluLayer("Name","relu_4")
    maxPooling2dLayer(P3,"Name","maxpool_4","Stride",S3)

    convolution2dLayer(C3,chl*4,"Name","conv_5")
    reluLayer("Name","relu_5")
    maxPooling2dLayer(P3,"Name","maxpool_5","Stride",S3)

    flattenLayer("Name","flatten")
    dropoutLayer(0.2)
    fullyConnectedLayer(class_num,"Name","fc")
    softmaxLayer("Name","softmax")
    classificationLayer("Name","classoutput")];


lgraph = addLayers(lgraph,tempLayers);

% 清理辅助变量
clear tempLayers;

% % 显示网络结构
% analyzeNetwork(lgraph);

% 构建优化器
options = trainingOptions('sgdm',... % 随机梯度下降法
    'MiniBatchSize',256,... % 批大小
    'MaxEpochs',150,... % 轮数
    'InitialLearnRate',0.001,... % 学习率
    'ValidationData',Test,... % 验证集，这里是把测试集直接当验证集，方便观察效果
    'ValidationFrequency',10,...
    'Verbose',1,...
    'ExecutionEnvironment','auto',... % 自动选CPU/GPU运行
    'Plots','none');

%% 训练初始化
% for i=1:Num_Model
%     %% 训练CNN模型
%     trainedCfrNet = trainNetwork(Train,lgraph,options); % 训练
%     cnn_pred = classify(trainedCfrNet,Test); % 测试
%     accuracy = mean(cnn_pred == Test.Labels);
%     disp([name,' - ',num2str(i)]);
%     disp(['测试集准确率：',num2str(100*accuracy),'%']);
%     % plotconfusion(Test.Labels, cnn_pred); % 混淆矩阵
% 
%     % 从flatten提取特征向量
%     features_train = activations(trainedCfrNet, Train, 'flatten',OutputAs="rows"); 
%     features_test = activations(trainedCfrNet, Test, 'flatten',OutputAs="rows");
%     %% 加入SVM分类
%     svm = fitcecoc(features_train, Train.Labels);
%     predictedLabels = predict(svm, features_test);
%     accuracy_svm = mean(predictedLabels == Test.Labels);
% 
%     %% 加入KNN分类
%     knn=fitcknn(features_train, Train.Labels, 'Numneighbors', 1);
%     knnpre=predict(knn, features_test);
%     accuracy_knn = mean(knnpre == Test.Labels);
% 
%     %% 加入随机森林分类
%     tree=TreeBagger(150, features_train, Train.Labels);
%     treepre=predict(tree, features_test);
%     accuracy_tree = mean(treepre == Test.Labels);
% end
% 初始化用于存储每次结果的数组
acc_cnn_all = zeros(Num_Model, 1);
acc_svm_all = zeros(Num_Model, 1);
acc_knn_all = zeros(Num_Model, 1);
acc_tree_all = zeros(Num_Model, 1);

for i=1:Num_Model
    %% 训练CNN模型
    trainedCfrNet = trainNetwork(Train,lgraph,options); 
    cnn_pred = classify(trainedCfrNet,Test); 
    accuracy = mean(cnn_pred == Test.Labels);
    acc_cnn_all(i) = accuracy; % 记录
    
    disp([name,' - 轮次：',num2str(i)]);
    
    % 从flatten提取特征向量
    features_train = activations(trainedCfrNet, Train, 'flatten',OutputAs="rows"); 
    features_test = activations(trainedCfrNet, Test, 'flatten',OutputAs="rows");
    
    %% 加入SVM分类
    svm = fitcecoc(features_train, Train.Labels);
    predictedLabels = predict(svm, features_test);
    accuracy_svm = mean(predictedLabels == Test.Labels);
    acc_svm_all(i) = accuracy_svm; % 记录
    
    %% 加入KNN分类
    knn = fitcknn(features_train, Train.Labels, 'Numneighbors', 1);
    knnpre = predict(knn, features_test);
    accuracy_knn = mean(knnpre == Test.Labels);
    acc_knn_all(i) = accuracy_knn; % 记录
    
    %% 加入随机森林分类
    tree = TreeBagger(150, features_train, Train.Labels);
    treepre_labels = predict(tree, features_test);
    % 注意：TreeBagger返回的是cell类型标签，需要转换后比较
    accuracy_tree = mean(categorical(treepre_labels) == Test.Labels);
    acc_tree_all(i) = accuracy_tree; % 记录
end

%% 最终统计与显示
fprintf('\n%s\n', repmat('=', 1, 30)); % 使用 %s 格式化输出
fprintf('最终统计结果 (均值 ± 标准差):\n');
fprintf('%s\n', repmat('-', 1, 30));

show_result('CNN 准确度', acc_cnn_all);
show_result('SVM 准确度', acc_svm_all);
show_result('KNN 准确度', acc_knn_all);
show_result('Tree准确度', acc_tree_all);

% 定义显示格式的辅助函数（保持不变）
function show_result(label, data)
    avg = mean(data) * 100;
    stdev = std(data) * 100;
    fprintf('%s: %.2f%% ± %.2f%%\n', label, avg, stdev);
end