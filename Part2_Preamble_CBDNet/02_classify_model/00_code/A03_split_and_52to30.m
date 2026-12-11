% 03_split_and_52to30.m
% 对齐师姐 picture52_to_30.m + 7:3 按类别随机划分：
%   1) 读取 02_png_52sub\<tag>\{d,du,f,fu,s,su,z}\ 下 500x52x3 无损 PNG
%   2) 严格按师姐 select30 抽取 30 子载波得 500x30x3 无损 PNG
%   3) 按类别随机 7:3 划分（510 train / 222 test，与 K:\lqh\2dB_30sub 比例和扁平 7 类目录完全一致）
%   4) 输出到 03_png_30sub\<tag>\{train,test}\{d,du,f,fu,s,su,z}\ 并记录 split_manifest.csv

clear; clc;

%% 参数配置（同一 splitSeed 保证所有方法使用完全同一份 510/222 划分）
tagList = { ...
    '30dB_raw', ...
    '10dB_raw', '10dB_wavelet', '10dB_A1', '10dB_A2', '10dB_A3', '10dB_B1', '10dB_B2', '10dB_B3', ...
    '5dB_raw',  '5dB_wavelet',  '5dB_A1',  '5dB_A2',  '5dB_A3',  '5dB_B1',  '5dB_B2',  '5dB_B3',  ...
    '2dB_raw',  '2dB_wavelet',  '2dB_A1',  '2dB_A2',  '2dB_A3',  '2dB_B1',  '2dB_B2',  '2dB_B3'};
splitSeed = 20261202;
v3Root    = 'E:\kqd\科研\Base\CSI_Denoising\02_classify_model';

% 师姐 picture52_to_30.m 完全一致的 30 子载波索引
select30 = [1, 2, 3:2:25, 26, 27, 28:2:50, 51, 52];
assert(numel(select30) == 30, 'select30 长度必须为 30');
actions = {'d', 'du', 'f', 'fu', 's', 'su', 'z'};

for gIdx = 1:numel(tagList)
    tag     = tagList{gIdx};
    inRoot  = fullfile(v3Root, '02_png_52sub', tag);
    outRoot = fullfile(v3Root, '03_png_30sub', tag);

    if ~isfolder(inRoot)
        fprintf('[skip] 尚未生成 52 子载波 PNG: %s\n', tag);
        continue;
    end
    if isfolder(outRoot) && isfile(fullfile(outRoot, 'split_manifest.csv'))
        fprintf('[skip] 03_png_30sub\\%s 已有完整划分，跳过。\n', tag);
        continue;
    end
    if isfolder(outRoot)
        rmdir(outRoot, 's');
    end
    mkdir(outRoot);

    rng(splitSeed, 'twister');
    manifestRows = {};
    nTrainTotal = 0;
    nTestTotal  = 0;

for a = 1:numel(actions)
    cls = actions{a};
    clsInDir = fullfile(inRoot, cls);
    files = dir(fullfile(clsInDir, '*.png'));
    % 按文件名固定排序后再随机打乱，确保划分可复现
    [~, ord] = sort({files.name});
    files = files(ord);

    nCls = numel(files);
    nTrain = round(0.7 * nCls); % 102->71, 120->84；总计 6*71+84=510, 6*31+36=222
    perm = randperm(nCls);
    isTrain = false(1, nCls);
    isTrain(perm(1:nTrain)) = true;

    trDir = fullfile(outRoot, 'train', cls);
    teDir = fullfile(outRoot, 'test',  cls);
    mkdir(trDir);
    mkdir(teDir);

    for k = 1:nCls
        fn = files(k).name;
        img = imread(fullfile(clsInDir, fn)); % uint8, 500 x 52 x 3
        if size(img, 1) == 52
            img52 = img;
        elseif size(img, 2) == 52
            img52 = permute(img, [2, 1, 3]); % 52 x 500 x 3
        else
            error('PNG 尺寸异常: %s (%s)', fn, mat2str(size(img)));
        end

        % 52 -> 30 并转回 500 x 30 x 3，无损 PNG 保存
        img30 = permute(img52(select30, :, :), [2, 1, 3]);
        if isTrain(k)
            sp = 'train';
            outDir = trDir;
            nTrainTotal = nTrainTotal + 1;
        else
            sp = 'test';
            outDir = teDir;
            nTestTotal = nTestTotal + 1;
        end
        imwrite(uint8(img30), fullfile(outDir, fn));
        manifestRows(end+1, :) = {sp, cls, fn}; %#ok<AGROW>
    end
    fprintf('  [%s] 总计 %3d -> train %2d / test %2d\n', cls, nCls, nTrain, nCls - nTrain);
end

T = cell2table(manifestRows, 'VariableNames', {'split', 'class', 'filename'});
writetable(T, fullfile(outRoot, 'split_manifest.csv'));
fprintf('=== 03_split_and_52to30 完成 [%s]：train=%d, test=%d, total=%d (seed=%d) ===\n', ...
    tag, nTrainTotal, nTestTotal, nTrainTotal + nTestTotal, splitSeed);
end
