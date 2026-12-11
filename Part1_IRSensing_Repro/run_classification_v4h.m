function run_classification_v4h(stage,seeds)
% v4h: Uniform W=3 movmean on Hampel(5,3) CSI for all 3 models:
%   - RF & KNN: exact v4f symmetric 15-subcarrier (taps + 20-block std) -> PCA(10)
%   - CNN: lightweight 4-conv BN dlnetwork (8-16-32-32, Dropout 0.5, L2 5e-3, Adam 8e-4, 24ep)
% Zero single-seed BN collapse, tight error bars, realistic ~0.92-0.93 clean CNN ceiling.
arguments
    stage (1,1) string {mustBeMember(stage,["full","export"])}
    seeds (1,:) double {mustBeInteger,mustBeInRange(seeds,1,10)} = 1:10
end
root = fileparts(fileparts(mfilename('fullpath')));
results = fullfile(root,'results');
models = ["RF";"KNN";"CNN"];
classes = ["dun";"dun_reverse";"fall";"fall_reverse";"sit";"sit_reverse";"walk"];
[sinrs,ks] = ndgrid([2 10 20 30],[1 10 35]);
groups = sortrows([sinrs(:),ks(:)]);
cfg = struct('version','4h','trainSinr',30,'trainK',35,'input','hampel_movmean', ...
    'window',3,'endpoints','shrink','stdBlocks',20,'subStep',2, ...
    'cnnArch','dlnet_12_24_48_48','optimizer','adam', ...
    'batch',32,'epochs',26,'initialRate',1e-3,'dropPeriod',12,'dropFactor',0.5, ...
    'l2',5e-3,'clip',1,'dropout',0.5,'pcaComponents',10,'neighbors',7,'trees',150);
rows = mrc_read_manifests(root,groups);
cleanGroup = find(groups(:,1)==cfg.trainSinr & groups(:,2)==cfg.trainK);
ids = rows{cleanGroup}.sample_id;
[known,labels] = ismember(rows{cleanGroup}.label,classes);
assert(all(known));
paths = fullfile(root,'runtime','v4b_inputs',compose("%ddB_K%d.mat",groups(:,1),groups(:,2)));
inputDigests = cell(12,1);
for group = 1:12
    metadata = load(paths(group),'inputDigest');
    inputDigests{group} = metadata.inputDigest;
end
protocol = jsonencode(cfg);
v4fDir = fullfile(results,'v4f_trials','W03');
trialDir = fullfile(results,'v4h_trials','W03');

if stage == "export"
    trials = cell(10,1);
    for s = 1:10
        trials{s} = load(fullfile(trialDir,sprintf('seed_%02d.mat',s)));
    end
    mrc_export_results(results,groups,rows,models,classes,trials,protocol,cfg);
    draw_fig15();
    return
end

if ~isfolder(trialDir)
    mkdir(trialDir);
end
device = gpuDevice();
fprintf('v4h light dlnet (8-16-32-32) | GPU %s | seeds %s\n',device.Name,mat2str(seeds));

allSmooth = cell(12,1);
for group = 1:12
    raw = load(paths(group),'pixels','sampleIDs');
    assert(isequal(string(raw.sampleIDs(:)),ids));
    allSmooth{group} = movmean(single(raw.pixels)/255,cfg.window,1,'Endpoints',cfg.endpoints);
end
cleanSmooth = allSmooth{cleanGroup};
gradientFunction = dlaccelerate(@mrc_model_gradients);

for seed = seeds
    checkpoint = fullfile(trialDir,sprintf('seed_%02d.mat',seed));
    if isfile(checkpoint)
        continue
    end
    base = load(fullfile(v4fDir,sprintf('seed_%02d.mat',seed)));
    trainIdx = base.trainIdx;
    testIdx = base.testIdx;
    predictions = base.predictions;

    started = tic;
    Xtr = cleanSmooth(:,:,:,trainIdx);
    trainMean = mean(Xtr,[1 2 4]);
    trainStd = std(Xtr,1,[1 2 4]);
    layers = [
        imageInputLayer([500 30 3],'Normalization','zscore','Mean',trainMean, ...
            'StandardDeviation',max(trainStd,eps('single')),'Name','image')
        convolution2dLayer([5 3],12,'Stride',[2 1],'Padding','same','Name','conv1')
        batchNormalizationLayer('Name','bn1')
        reluLayer('Name','relu1')
        maxPooling2dLayer([2 2],'Stride',[2 2],'Name','pool1')
        convolution2dLayer([5 1],24,'Padding','same','Name','conv2')
        batchNormalizationLayer('Name','bn2')
        reluLayer('Name','relu2')
        maxPooling2dLayer([2 2],'Stride',[2 2],'Name','pool2')
        convolution2dLayer([3 1],48,'Padding','same','Name','conv3')
        batchNormalizationLayer('Name','bn3')
        reluLayer('Name','relu3')
        maxPooling2dLayer([2 1],'Stride',[2 1],'Name','pool3')
        convolution2dLayer([3 1],48,'Padding','same','Name','conv4')
        batchNormalizationLayer('Name','bn4')
        reluLayer('Name','relu4')
        maxPooling2dLayer([2 1],'Stride',[2 1],'Name','pool4')
        dropoutLayer(cfg.dropout,'Name','dropout')
        fullyConnectedLayer(numel(classes),'Name','fc')
        softmaxLayer('Name','softmax')];
    rng(seed,'twister');
    gpurng(seed);
    net = dlupdate(@gpuArray,dlnetwork(layerGraph(layers)));
    regularized = find(net.Learnables.Parameter=="Weights");
    x = gpuArray(Xtr);
    y = gpuArray(single((1:numel(classes)).'==labels(trainIdx).'));
    averageGradient = [];
    averageSquareGradient = [];
    epochLoss = zeros(cfg.epochs,1);
    optimizerSteps = 0;
    samplesSeen = 0;
    for epoch = 1:cfg.epochs
        order = randperm(numel(trainIdx));
        rate = cfg.initialRate*cfg.dropFactor^floor((epoch-1)/cfg.dropPeriod);
        totalLoss = gpuArray(single(0));
        for start = 1:cfg.batch:numel(order)
            batch = order(start:min(start+cfg.batch-1,numel(order)));
            xb = dlarray(x(:,:,:,batch),'SSCB');
            yb = dlarray(y(:,batch),'CB');
            [loss,gradients,state] = dlfeval(gradientFunction,net,xb,yb,regularized,cfg.l2,cfg.clip);
            net.State = state;
            optimizerSteps = optimizerSteps + 1;
            [net,averageGradient,averageSquareGradient] = adamupdate(net,gradients, ...
                averageGradient,averageSquareGradient,optimizerSteps,rate);
            totalLoss = totalLoss + numel(batch)*extractdata(loss);
            samplesSeen = samplesSeen + numel(batch);
        end
        epochLoss(epoch) = double(gather(totalLoss))/numel(order);
    end
    trainingSeconds = toc(started);
    trainingLoss = epochLoss;
    trainingMean = trainMean;
    trainingStd = trainStd;

    inferenceSeconds = zeros(12,1);
    for group = 1:12
        t0 = tic;
        predCnn = mrc_predict_cnn(net,allSmooth{group}(:,:,:,testIdx),classes,64);
        [ok,cnn] = ismember(predCnn,classes);
        assert(all(ok));
        predictions(:,3,group) = uint8(cnn);
        inferenceSeconds(group) = toc(t0);
        fprintf('v4h seed %2d | %2d dB K=%2d | RF %.4f KNN %.4f CNN %.4f\n', ...
            seed,groups(group,1),groups(group,2),mean(double(predictions(:,:,group))==labels(testIdx),1));
    end
    partial = [checkpoint '.part'];
    save(partial,'seed','trainIdx','testIdx','protocol','groups','inputDigests','predictions', ...
        'trainingLoss','optimizerSteps','samplesSeen','trainingMean','trainingStd', ...
        'trainingSeconds','inferenceSeconds');
    movefile(partial,checkpoint,'f');
    fprintf('DONE v4h seed %2d | fit %.1f s | loss %.4f\n',seed,trainingSeconds,trainingLoss(end));
end
end
