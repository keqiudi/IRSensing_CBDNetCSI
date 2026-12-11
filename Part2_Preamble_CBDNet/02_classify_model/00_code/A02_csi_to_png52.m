% 02_csi_to_png52.m
% 对齐师姐 csi_to_image_dir.m：
%   1) 读取 01_action_windows\<tag>\test{2,3,4}\windows_single\ 下三根天线 (r0/r1/r2) 的 500x52 single 窗口
%   2) cat(3, ant0, ant1, ant2) 拼成 500x52x3（不做 NormActCSI 归一化）
%   3) 按师姐同款命名保存为无损 .png：csi_<rec>_Action<act>_<volNum>.png
%      并按 7 类动作归入 02_png_52sub\<tag>\{d,du,f,fu,s,su,z}\

clear; clc;

%% 参数配置（自动处理 01_action_windows 下已存在的全部组，已生成完的自动跳过）
tagList = { ...
    '30dB_raw', ...
    '10dB_raw', '10dB_wavelet', '10dB_A1', '10dB_A2', '10dB_A3', '10dB_B1', '10dB_B2', '10dB_B3', ...
    '5dB_raw',  '5dB_wavelet',  '5dB_A1',  '5dB_A2',  '5dB_A3',  '5dB_B1',  '5dB_B2',  '5dB_B3',  ...
    '2dB_raw',  '2dB_wavelet',  '2dB_A1',  '2dB_A2',  '2dB_A3',  '2dB_B1',  '2dB_B2',  '2dB_B3'};
v3Root  = 'E:\kqd\科研\Base\CSI_Denoising\02_classify_model';
testDirs = {'test2', 'test3', 'test4'};

for gIdx = 1:numel(tagList)
    tag     = tagList{gIdx};
    winRoot = fullfile(v3Root, '02_action_windows', tag);
    outRoot = fullfile(v3Root, '02_png_52sub', tag);
    if ~isfolder(winRoot)
        fprintf('[skip] 尚未生成窗口目录: %s\n', tag);
        continue;
    end
    if isfolder(outRoot) && numel(dir(fullfile(outRoot, '**', '*.png'))) == 732
        fprintf('[skip] 02_png_52sub\\%s 已有完整 732 张 PNG，跳过。\n', tag);
        continue;
    end
    if exist(outRoot, 'dir')
        rmdir(outRoot, 's');
    end
    mkdir(outRoot);
    totalSaved = 0;

for t = 1:numel(testDirs)
    volName = testDirs{t};
    tok = regexp(volName, '^test(\d+)$', 'tokens', 'once');
    volSuffix = tok{1}; % '2', '3', '4'

    winDir = fullfile(winRoot, volName, 'windows_single');
    if ~isfolder(winDir)
        error('找不到窗口目录: %s，请先运行 01_action_segmentation.m', winDir);
    end

    % 查找所有 r0_*_Action*_WIN，配对同名的 r1 / r2
    r0Files = dir(fullfile(winDir, 'r0_*_Action*_WIN'));
    fprintf('[%s] 找到 %d 组 r0 动作窗口...\n', volName, numel(r0Files));

    for k = 1:numel(r0Files)
        fn0 = r0Files(k).name;
        % 解析 r0_<rec>_Action<act>_WIN
        m = regexp(fn0, '^r0_([dfsz]\d+)_Action(\d+)_WIN$', 'tokens', 'once');
        if isempty(m)
            warning('跳过未识别文件名: %s', fn0);
            continue;
        end
        recCode = m{1};              % 如 'd1', 'f5', 's2', 'z3'
        actNum  = str2double(m{2});  % 1..12

        f0 = fullfile(winDir, sprintf('r0_%s_Action%d_WIN', recCode, actNum));
        f1 = fullfile(winDir, sprintf('r1_%s_Action%d_WIN', recCode, actNum));
        f2 = fullfile(winDir, sprintf('r2_%s_Action%d_WIN', recCode, actNum));
        if ~isfile(f0) || ~isfile(f1) || ~isfile(f2)
            warning('缺少三根天线配对，跳过: %s/%s Action%d', volName, recCode, actNum);
            continue;
        end

        data_ant0 = load_csi_win(f0, 52); % 500 x 52
        data_ant1 = load_csi_win(f1, 52);
        data_ant2 = load_csi_win(f2, 52);
        if ~isequal(size(data_ant0), [500, 52]) || ~isequal(size(data_ant1), [500, 52]) || ~isequal(size(data_ant2), [500, 52])
            error('窗口尺寸不是 500x52: %s/%s Action%d', volName, recCode, actNum);
        end

        % 直接拼接三根天线为 RGB，不做 NormActCSI 归一化（与师姐 csi_to_image_dir.m 一致）
        img52 = cat(3, data_ant0, data_ant1, data_ant2);

        % 映射为师姐 7 类标签：d/du, f/fu, s/su, z
        prefix = recCode(1);
        if prefix == 'z'
            clsName = 'z';
        elseif mod(actNum, 2) == 1
            clsName = prefix;         % 奇数动作：正向 (d, f, s)
        else
            clsName = [prefix 'u'];   % 偶数动作：反向 (du, fu, su)
        end

        outClsDir = fullfile(outRoot, clsName);
        if ~isfolder(outClsDir)
            mkdir(outClsDir);
        end

        % 师姐同款命名：csi_<rec>_Action<act>_<vol>.png
        outName = sprintf('csi_%s_Action%d_%s.png', recCode, actNum, volSuffix);
        imwrite(img52, fullfile(outClsDir, outName));
        totalSaved = totalSaved + 1;
    end
end

fprintf('=== 02_csi_to_png52 完成 [%s]：共生成 %d 张 500x52x3 无损 PNG ===\n', tag, totalSaved);
end

function csi = load_csi_win(filePath, nSubc)
    fid = fopen(filePath, 'r');
    if fid == -1
        error('无法打开窗口文件: %s', filePath);
    end
    rawData = fread(fid, 'single');
    fclose(fid);
    csi = reshape(rawData, nSubc, [])'; % 500 x 52
end
