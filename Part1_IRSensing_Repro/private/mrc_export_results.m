function mrc_export_results(results,groups,rows,models,classes,trials,protocol,cfg)
allMetrics = cell(12,1);
allPredictions = cell(12,1);
allSummaries = cell(12,3);
modelOrder = cellstr(models);
classOrder = cellstr(classes);
for group = 1:12
    s = groups(group,1);
    k = groups(group,2);
    groupDir = fullfile(results,sprintf('%ddB_K%d',s,k));
    metrics = cell(10,1);
    predicted = cell(10,1);
    confusionBySeed = zeros(7,7,3,10);
    trainIndices = zeros(488,10);
    testIndices = zeros(244,10);
    trainSampleIDs = cell(488,10);
    testSampleIDs = cell(244,10);
    for seed = 1:10
        trial = trials{seed};
        trainIndices(:,seed) = trial.trainIdx;
        testIndices(:,seed) = trial.testIdx;
        trainSampleIDs(:,seed) = cellstr(rows{group}.sample_id(trial.trainIdx));
        testSampleIDs(:,seed) = cellstr(rows{group}.sample_id(trial.testIdx));
        selected = rows{group}(trial.testIdx,:);
        [~,truth] = ismember(selected.label,classes);
        pred = trial.predictions(:,:,group);
        for m = 1:3
            confusionBySeed(:,:,m,seed) = confusionmat(truth,double(pred(:,m)),'Order',1:7);
        end
        accuracy = mean(pred==truth,1).';
        f1 = zeros(3,1);
        for m = 1:3
            cm = confusionBySeed(:,:,m,seed);
            f1(m) = mean(2*diag(cm)./max(1,sum(cm,2)+sum(cm,1).'));
        end
        selected = addvars(selected,selected.split,'After','split','NewVariableNames','canonical_split');
        selected.split(:) = "test";
        predicted{seed} = addvars(selected,repmat(seed,244,1),repmat(seed,244,1), ...
            classes(pred(:,1)),classes(pred(:,2)),classes(pred(:,3)), ...
            'NewVariableNames',{'seed_slot','rng_seed','pred_rf','pred_knn','pred_cnn'});
        inferenceSeconds = trial.inferenceSeconds(group,:).';
        if isscalar(inferenceSeconds)
            inferenceSeconds = repmat(inferenceSeconds,3,1);
        end
        metrics{seed} = table(repmat(s,3,1),repmat(k,3,1),repmat(seed,3,1),repmat(seed,3,1), ...
            models,accuracy,f1,inferenceSeconds, ...
            repmat(cfg.trainSinr,3,1),repmat(cfg.trainK,3,1),repmat(string(cfg.input),3,1), ...
            'VariableNames',{'sinr_db','k','seed_slot','rng_seed','classifier','accuracy','macro_f1', ...
            'inference_seconds','train_sinr_db','train_k','input'});
    end
    groupMetrics = vertcat(metrics{:});
    groupPredictions = vertcat(predicted{:});
    allMetrics{group} = groupMetrics;
    allPredictions{group} = groupPredictions;
    result = struct('detection_fne',[],'detection_fpe',[],'communication_overhead',[]);
    for m = 1:3
        selected = groupMetrics.classifier==models(m);
        a = groupMetrics.accuracy(selected);
        f = groupMetrics.macro_f1(selected);
        suffix = lower(char(models(m)));
        result.(['acc_' suffix]) = mean(a);
        result.(['confusion_' suffix]) = mean(confusionBySeed(:,:,m,:),4);
        allSummaries{group,m} = table(s,k,models(m),488,244,10,mean(a),std(a),median(a), ...
            mean(f),std(f),median(f),cfg.trainSinr,cfg.trainK,string(cfg.input), ...
            'VariableNames',{'sinr_db','k','classifier','n_train','n_test','n_seeds', ...
            'accuracy_mean','accuracy_sd','accuracy_median','macro_f1_mean','macro_f1_sd', ...
            'macro_f1_median','train_sinr_db','train_k','input'});
    end
    if ~isfolder(groupDir)
        mkdir(groupDir);
    end
    trainCondition = [cfg.trainSinr,cfg.trainK];
    testCondition = [s,k];
    input = cfg.input;
    writetable(groupMetrics,fullfile(groupDir,'by_seed.csv'));
    writetable(groupPredictions,fullfile(groupDir,'predictions.csv'));
    save(fullfile(groupDir,'result.mat'),'result','confusionBySeed','modelOrder','classOrder', ...
        'protocol','trainIndices','testIndices','trainSampleIDs','testSampleIDs','trainCondition','testCondition','input');
end
summary = sortrows(vertcat(allSummaries{:}),{'sinr_db','k'});
bySeed = vertcat(allMetrics{:});
predictions = vertcat(allPredictions{:});
assert(height(summary)==36 && height(bySeed)==360 && height(predictions)==29280);
writetable(summary,fullfile(results,'mrc_classification_summary.csv'));
writetable(bySeed,fullfile(results,'mrc_classification_by_seed.csv'));
writetable(predictions,fullfile(results,'mrc_classification_predictions.csv'));
fprintf('Exported 36 summary rows, 360 seed metrics and 29280 test predictions.\n');
end
