function [net,epochLoss,iteration,seen] = mrc_train_cnn(pixels,labels,classCount,cfg,gradientFunction)
train = single(pixels);
if isa(pixels,'uint8')
    train = train/255;
end
trainMean = mean(train,[1 2 4]);
trainStd = std(train,1,[1 2 4]);
layers = [
    imageInputLayer([500 30 3],'Normalization','zscore','Mean',trainMean, ...
        'StandardDeviation',max(trainStd,eps('single')),'Name','image')
    convolution2dLayer([5 3],16,'Stride',[2 1],'Padding','same','Name','conv1')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu1')
    maxPooling2dLayer([2 2],'Stride',[2 2],'Name','pool1')
    convolution2dLayer([5 1],32,'Padding','same','Name','conv2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu2')
    maxPooling2dLayer([2 2],'Stride',[2 2],'Name','pool2')
    convolution2dLayer([3 1],64,'Padding','same','Name','conv3')
    batchNormalizationLayer('Name','bn3')
    reluLayer('Name','relu3')
    maxPooling2dLayer([2 1],'Stride',[2 1],'Name','pool3')
    convolution2dLayer([3 1],64,'Padding','same','Name','conv4')
    batchNormalizationLayer('Name','bn4')
    reluLayer('Name','relu4')
    maxPooling2dLayer([2 1],'Stride',[2 1],'Name','pool4')
    dropoutLayer(cfg.dropout,'Name','dropout')
    fullyConnectedLayer(classCount,'Name','fc')
    softmaxLayer('Name','softmax')];
net = dlupdate(@gpuArray,dlnetwork(layerGraph(layers)));
regularized = find(net.Learnables.Parameter=="Weights");
x = gpuArray(train);
y = gpuArray(single((1:classCount).'==labels.'));
averageGradient = [];
averageSquareGradient = [];
epochLoss = zeros(cfg.epochs,1);
iteration = 0;
seen = 0;
for epoch = 1:cfg.epochs
    order = randperm(numel(labels));
    rate = cfg.initialRate*cfg.dropFactor^floor((epoch-1)/cfg.dropPeriod);
    totalLoss = gpuArray(single(0));
    for start = 1:cfg.batch:numel(order)
        batch = order(start:min(start+cfg.batch-1,numel(order)));
        xb = dlarray(x(:,:,:,batch),'SSCB');
        yb = dlarray(y(:,batch),'CB');
        [loss,gradients,state] = dlfeval(gradientFunction,net,xb,yb,regularized,cfg.l2,cfg.clip);
        net.State = state;
        iteration = iteration + 1;
        [net,averageGradient,averageSquareGradient] = adamupdate(net,gradients, ...
            averageGradient,averageSquareGradient,iteration,rate);
        totalLoss = totalLoss + numel(batch)*extractdata(loss);
        seen = seen + numel(batch);
    end
    epochLoss(epoch) = double(gather(totalLoss))/numel(order);
end
assert(all(isfinite(epochLoss)) && seen==cfg.epochs*numel(labels));
assert(iteration==cfg.epochs*ceil(numel(labels)/cfg.batch));
end
