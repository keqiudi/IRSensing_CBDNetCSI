function run_classification_v4f(stage,seeds)
% v4f: Uniform W=3 movmean on Hampel(5,3) CSI for all 3 models:
%   - RF & KNN: symmetric 15-subcarrier (taps + 20-block std) -> train-fitted zscore + PCA(10)
%   - CNN: original CNN_lcy(1).m small-kernel 4-conv + BN + Dropout(0.5) + L2(1e-2) + Adam(3e-4, 25ep)
% Trained once per seed on clean 30 dB K=35 (488 train), evaluated on all 12 (SINR, K) held-out sets (244 test).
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
cfg = struct('version','4f','trainSinr',30,'trainK',35,'input','hampel_movmean', ...
    'window',3,'endpoints','shrink','stdBlocks',20,'subStep',2, ...
    'cnnArch','CNN_lcy_small_BN4','optimizer','adam', ...
    'batch',32,'epochs',25,'initialRate',3e-4,'dropPeriod',12,'dropFactor',0.5, ...
    'l2',1e-2,'clip',1,'dropout',0.5,'pcaComponents',10,'neighbors',7,'trees',150);
rows = mrc_read_manifests(root,groups);
cleanGroup = find(groups(:,1)==cfg.trainSinr & groups(:,2)==cfg.trainK);
ids = rows{cleanGroup}.sample_id;
split = mrc_make_splits(rows{cleanGroup});
[known,labels] = ismember(rows{cleanGroup}.label,classes);
assert(all(known));
paths = fullfile(root,'runtime','v4b_inputs',compose("%ddB_K%d.mat",groups(:,1),groups(:,2)));
inputDigests = cell(12,1);
for group = 1:12
    metadata = load(paths(group),'inputDigest');
    inputDigests{group} = metadata.inputDigest;
end
protocol = jsonencode(cfg);
trialDir = fullfile(results,'v4f_trials','W03');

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
fprintf('v4f uniform W=3 | GPU %s | seeds %s\n',device.Name,mat2str(seeds));

allSmooth = cell(12,1);
allFeats = cell(12,1);
for group = 1:12
    raw = load(paths(group),'pixels','sampleIDs');
    assert(isequal(string(raw.sampleIDs(:)),ids));
    S = movmean(single(raw.pixels)/255,cfg.window,1,'Endpoints',cfg.endpoints);
    allSmooth{group} = S;
    allFeats{group} = extract_features(S,cfg.stdBlocks,cfg.subStep);
end
cleanSmooth = allSmooth{cleanGroup};
cleanFeats = allFeats{cleanGroup};

layers = [
    imageInputLayer([500 30 3],'Normalization','zscore','Name','CSI_in')
    convolution2dLayer([2 2],16,'Name','conv')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu')
    maxPooling2dLayer([4 2],'Stride',[4 2],'Name','maxpool')
    convolution2dLayer([2 1],32,'Name','conv_2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu_2')
    maxPooling2dLayer([2 1],'Stride',[2 1],'Name','maxpool_2')
    convolution2dLayer([2 1],64,'Name','conv_4')
    batchNormalizationLayer('Name','bn3')
    reluLayer('Name','relu_4')
    maxPooling2dLayer([2 1],'Stride',[2 1],'Name','maxpool_4')
    convolution2dLayer([2 1],64,'Name','conv_5')
    batchNormalizationLayer('Name','bn4')
    reluLayer('Name','relu_5')
    maxPooling2dLayer([2 1],'Stride',[2 1],'Name','maxpool_5')
    flattenLayer('Name','flatten')
    dropoutLayer(cfg.dropout,'Name','drop')
    fullyConnectedLayer(numel(classes),'Name','fc')
    softmaxLayer('Name','softmax')
    classificationLayer('Name','out')];

yCat = categorical(classes(labels), classes);

for seed = seeds
    checkpoint = fullfile(trialDir,sprintf('seed_%02d.mat',seed));
    if isfile(checkpoint)
        continue
    end
    trainIdx = find(~split(:,seed));
    testIdx = find(split(:,seed));
    started = tic;

    % Fit RF & KNN on clean 30 dB K=35
    XtrF = cleanFeats(trainIdx,:);
    transform.center = mean(XtrF,1);
    transform.scale = std(XtrF,0,1);
    transform.scale(transform.scale < 1e-8) = 1;
    XtrZ = (XtrF - transform.center) ./ transform.scale;
    [transform.basis,scoreTr,~,~,~,transform.pcaMean] = pca(XtrZ,'NumComponents',cfg.pcaComponents);
    rng(seed,'twister');
    forest = TreeBagger(cfg.trees,scoreTr,labels(trainIdx),'Method','classification');
    neighbors = fitcknn(scoreTr,labels(trainIdx),'NumNeighbors',cfg.neighbors,'Distance','euclidean');

    % Fit CNN on clean 30 dB K=35
    rng(seed,'twister');
    gpurng(seed);
    opts = trainingOptions(cfg.optimizer, ...
        'InitialLearnRate',cfg.initialRate, ...
        'LearnRateSchedule','piecewise', ...
        'LearnRateDropPeriod',cfg.dropPeriod, ...
        'LearnRateDropFactor',cfg.dropFactor, ...
        'L2Regularization',cfg.l2, ...
        'MaxEpochs',cfg.epochs, ...
        'MiniBatchSize',cfg.batch, ...
        'Shuffle','every-epoch', ...
        'GradientThreshold',cfg.clip, ...
        'ExecutionEnvironment','gpu', ...
        'Verbose',false);
    [net,info] = trainNetwork(cleanSmooth(:,:,:,trainIdx),yCat(trainIdx),layers,opts);
    trainingSeconds = toc(started);
    trainingLoss = double(info.TrainingLoss(end));
    optimizerSteps = numel(info.TrainingLoss);
    samplesSeen = cfg.epochs * numel(trainIdx);
    trainingMean = net.Layers(1).Mean;
    trainingStd = net.Layers(1).StandardDeviation;

    predictions = zeros(244,3,12,'uint8');
    inferenceSeconds = zeros(12,1);
    for group = 1:12
        t0 = tic;
        XteZ = (allFeats{group}(testIdx,:) - transform.center) ./ transform.scale;
        scoreTe = (XteZ - transform.pcaMean) * transform.basis;
        rf = str2double(predict(forest,scoreTe));
        knn = predict(neighbors,scoreTe);
        predCnn = classify(net,allSmooth{group}(:,:,:,testIdx),'MiniBatchSize',64,'ExecutionEnvironment','gpu');
        [ok,cnn] = ismember(string(predCnn),classes);
        assert(all(ok));
        codes = [rf,knn,cnn];
        predictions(:,:,group) = uint8(codes);
        inferenceSeconds(group) = toc(t0);
        fprintf('v4f seed %2d | %2d dB K=%2d | RF %.4f KNN %.4f CNN %.4f\n', ...
            seed,groups(group,1),groups(group,2),mean(codes==labels(testIdx),1));
    end
    partial = [checkpoint '.part'];
    save(partial,'seed','trainIdx','testIdx','protocol','groups','inputDigests','predictions', ...
        'trainingLoss','optimizerSteps','samplesSeen','trainingMean','trainingStd', ...
        'trainingSeconds','inferenceSeconds');
    movefile(partial,checkpoint,'f');
    fprintf('DONE v4f seed %2d | fit %.1f s | loss %.4f\n',seed,trainingSeconds,trainingLoss);
end
end

function F = extract_features(S,nBlocks,subStep)
A = double(S);
n = size(A,4);
taps = A(5:10:500,1:subStep:30,:,:);
sub = A(:,1:subStep:30,:,:);
B = reshape(sub,500/nBlocks,nBlocks,size(sub,2),3,n);
sc = squeeze(std(B,0,1));
F = [reshape(taps,[],n).', reshape(sc,[],n).'];
end
