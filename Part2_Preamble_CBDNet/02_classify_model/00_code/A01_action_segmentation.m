% A01_action_segmentation.m
% 严格对齐师姐论文 Section III.B 公式 (7)(12)(13) 的自适应滑动方差整段区间自动截窗：
%   1) 读取 01_csi_data\<sinr>\test{2,3,4}\r{0,1,2}_*.mat 的整段 52 子载波原始幅度 CSI
%   2) PCA 第一主成分 score(:,1) -> 因果滑动平均 (窗长 K) -> 因果滑动样本方差 (窗长 L)
%   3) 取下半 50% 方差均值作为静态背景方差 E[sigma^2_static]，设阈值 theta = alpha * bgVar
%   4) 合并间隔 <= mergeGap 的过阈值整段区间，按整段正中间裁成定长 500 点 [start, end]
%   5) 若某天线未恰好检出 12 窗（无需任何外部人工标注）：
%      - 优先用同录波检出恰好 12 窗的兄弟天线节拍对齐（若本天线在 ±200 点内已有检出窗则保留本天线原窗，仅补缺失槽位）；
%      - 若三根天线均未恰好 12 窗，则在自身方差曲线上取 Top-12 最显著波段并居中裁 500 点。
%   6) 回到【未平滑的原始 CSI】切片，按 single 格式保存为 52x500 *_WIN，并保存索引 CSV 与汇总表

clear; clc;

%% 1. 路径与各 SINR 参数配置（论文 Section III.B 方案 A 参数）
sinrList = {'30dB', '10dB', '5dB', '2dB'};

csiBase = 'E:\kqd\科研\Base\CSI_Denoising\02_classify_model\01_raw_csi';
v3Root  = 'E:\kqd\科研\Base\CSI_Denoising\02_classify_model';

Fixed_Window_Length = 500;
half_len            = floor(Fixed_Window_Length / 2); % 250
EXPECTED_ACTIONS    = 12;
testDirs            = {'test2', 'test3', 'test4'};

for sIdx = 1:numel(sinrList)
    sinrTag = sinrList{sIdx};
    outTag  = [sinrTag '_raw'];
    csiRoot = fullfile(csiBase, sinrTag);
    outRoot = fullfile(v3Root, '02_action_windows', outTag);

    if isfolder(outRoot) && isfile(fullfile(outRoot, 'segmentation_summary.csv'))
        fprintf('[skip] 02_action_windows\\%s 已存在，跳过。\n', outTag);
        continue;
    end
    if isfolder(outRoot)
        rmdir(outRoot, 's');
    end
    mkdir(outRoot);

    % 按 SINR 取对应参数 (K, L, alpha, mergeGap)
    switch sinrTag
        case '30dB', K = 20; L = 20; alpha = 256; mergeGap = 250;
        case '10dB', K = 20; L = 20; alpha = 192; mergeGap = 250;
        case '5dB',  K = 20; L = 30; alpha = 80;  mergeGap = 350;
        case '2dB',  K = 20; L = 40; alpha = 72;  mergeGap = 350;
        otherwise,   error('未配置参数的 SINR: %s', sinrTag);
    end

    summaryRows = {};
    cntExact = 0; cntSibling = 0; cntTop12 = 0;

    for t = 1:numel(testDirs)
        volName  = testDirs{t};
        volInDir = fullfile(csiRoot, volName);
        winDir   = fullfile(outRoot, volName, 'windows_single');
        idxDir   = fullfile(outRoot, volName, 'indices');
        mkdir(winDir);
        mkdir(idxDir);

        r0List = dir(fullfile(volInDir, 'r0_*.mat'));
        [~, ord] = sort({r0List.name});
        r0List = r0List(ord);
        fprintf('=== [%s | %s] 共 %d 段录波 (K=%d, L=%d, alpha=%d, gap=%d) ===\n', ...
            sinrTag, volName, numel(r0List), K, L, alpha, mergeGap);

        for k = 1:numel(r0List)
            tok = regexp(r0List(k).name, '^r0_([dfsz]\d+)\.mat$', 'tokens', 'once');
            if isempty(tok), continue; end
            recCode = tok{1};

            csiCell  = cell(1, 3);
            varCell  = cell(1, 3);
            thrArr   = zeros(1, 3);
            spanCell = cell(1, 3);
            lenArr   = zeros(1, 3);
            goodAnts = [];

            for rx = 0:2
                matPath = fullfile(volInDir, sprintf('r%d_%s.mat', rx, recCode));
                S = load(matPath, 'csi');
                amp = double(S.csi); % 52 x T
                Tlen = size(amp, 2);
                lenArr(rx+1)  = Tlen;
                csiCell{rx+1} = amp.'; % T x 52

                [spans, localVar, thr] = detect_section3b_spans(amp, K, L, alpha, mergeGap, Fixed_Window_Length);
                spanCell{rx+1} = spans;
                varCell{rx+1}  = localVar;
                thrArr(rx+1)   = thr;
                if size(spans, 1) == EXPECTED_ACTIONS
                    goodAnts(end+1) = rx + 1; %#ok<AGROW>
                end
            end

            % 生成每根天线最终的 12 个 [start, end] 窗口
            for rx = 0:2
                Tlen     = lenArr(rx+1);
                csi      = csiCell{rx+1};
                spans    = spanCell{rx+1};
                localVar = varCell{rx+1};
                thr      = thrArr(rx+1);

                if size(spans, 1) == EXPECTED_ACTIONS
                    action_segments = spans;
                    methodTag = 'exact12_auto';
                    cntExact = cntExact + 1;
                elseif ~isempty(goodAnts)
                    % 用兄弟天线 12 个精确窗的归一化位置作参考；若本天线 ±200 点内已有检出窗则保留本天线原窗
                    relStart = zeros(EXPECTED_ACTIONS, 1);
                    for ga = goodAnts
                        relStart = relStart + spanCell{ga}(:, 1) / lenArr(ga);
                    end
                    relStart = relStart / numel(goodAnts);

                    usedOwn = false(size(spans, 1), 1);
                    finalSt = zeros(EXPECTED_ACTIONS, 1);
                    for a = 1:EXPECTED_ACTIONS
                        estSt = round(relStart(a) * Tlen);
                        % 检查本天线已有检测窗是否在 ±200 点内匹配
                        bestOwn = -1; bestDist = 201;
                        for j = 1:size(spans, 1)
                            if ~usedOwn(j)
                                d = abs(spans(j, 1) - estSt);
                                if d < bestDist
                                    bestDist = d; bestOwn = j;
                                end
                            end
                        end
                        if bestOwn > 0
                            finalSt(a) = spans(bestOwn, 1);
                            usedOwn(bestOwn) = true;
                        else
                            % 在估计中心 ±150 点内找本天线局部方差能量中心
                            estC = estSt + half_len - 1;
                            lo = max(1, estC - 150);
                            hi = min(Tlen, estC + 150);
                            seg = localVar(lo:hi);
                            seg(~isfinite(seg)) = 0;
                            if max(seg) > 0
                                pos = (lo:hi)';
                                w = max(seg - thr * 0.5, 0);
                                if sum(w) > 0
                                    cSnap = round(sum(pos .* w) / sum(w));
                                else
                                    [~, rmx] = max(seg);
                                    cSnap = lo + rmx - 1;
                                end
                            else
                                cSnap = estC;
                            end
                            finalSt(a) = min(max(cSnap - half_len + 1, 1), Tlen - Fixed_Window_Length + 1);
                        end
                    end
                    finalSt = sort(finalSt);
                    action_segments = [finalSt, finalSt + Fixed_Window_Length - 1];
                    methodTag = 'sibling_align';
                    cntSibling = cntSibling + 1;
                else
                    % 三根天线均未恰好 12 窗：若检出 >12 取峰值方差最强的前 12 段；若 <12 用 findpeaks(1000) 补齐
                    if size(spans, 1) > EXPECTED_ACTIONS
                        scores = zeros(size(spans, 1), 1);
                        for j = 1:size(spans, 1)
                            seg = localVar(spans(j,1):spans(j,2));
                            scores(j) = max(seg(isfinite(seg)));
                        end
                        [~, ordS] = sort(scores, 'descend');
                        keep = sort(ordS(1:EXPECTED_ACTIONS));
                        action_segments = spans(keep, :);
                    else
                        vMask = localVar;
                        vMask(~isfinite(vMask)) = 0;
                        vMask(1:half_len) = 0;
                        vMask(max(1, Tlen - 500):end) = 0;
                        [~, loc] = findpeaks(vMask, 'MinPeakDistance', 1000, 'SortStr', 'descend');
                        if numel(loc) < EXPECTED_ACTIONS
                            [~, loc] = findpeaks(vMask, 'MinPeakDistance', 600, 'SortStr', 'descend');
                        end
                        cTop = sort(loc(1:EXPECTED_ACTIONS));
                        stTop = min(max(cTop(:) - half_len + 1, 1), Tlen - Fixed_Window_Length + 1);
                        action_segments = [stTop, stTop + Fixed_Window_Length - 1];
                    end
                    methodTag = 'top12_fallback';
                    cntTop12 = cntTop12 + 1;
                end

                assert(size(action_segments, 1) == EXPECTED_ACTIONS, '窗口数非 12');
                assert(all(action_segments(:, 1) >= 1) && all(action_segments(:, 2) <= Tlen), '窗口越界');
                assert(all(action_segments(:, 2) - action_segments(:, 1) + 1 == Fixed_Window_Length), '窗口长度非 500');

                % 保存索引 CSV
                baseName = sprintf('r%d_%s', rx, recCode);
                writematrix(action_segments, fullfile(idxDir, [baseName '_action_indices.csv']));

                % 回到未平滑原始 CSI 切片并保存 single 格式 52x500 *_WIN
                for a = 1:EXPECTED_ACTIONS
                    st = action_segments(a, 1);
                    ed = action_segments(a, 2);
                    CSI_window_T = single(csi(st:ed, :)'); % 52 x 500
                    winFile = fullfile(winDir, sprintf('%s_Action%d_WIN', baseName, a));
                    fid = fopen(winFile, 'w');
                    fwrite(fid, CSI_window_T(:), 'single');
                    fclose(fid);
                end

                summaryRows(end+1, :) = {volName, recCode, rx, size(spans, 1), methodTag, EXPECTED_ACTIONS}; %#ok<AGROW>
            end
        end
    end

    T = cell2table(summaryRows, 'VariableNames', ...
        {'volunteer', 'recording', 'antenna', 'raw_detected', 'method', 'final_count'});
    writetable(T, fullfile(outRoot, 'segmentation_summary.csv'));

    fprintf('\n=== A01_action_segmentation 完成 [%s] ===\n', outTag);
    fprintf('  总文件数: %d -> 共输出 %d 组三通道动作\n', height(T), height(T)/3 * EXPECTED_ACTIONS);
    fprintf('  exact12_auto: %d | sibling_align: %d | top12_fallback: %d\n', ...
        cntExact, cntSibling, cntTop12);
end

function [spans, localVar, threshold] = detect_section3b_spans(amp, K, L, alpha, mergeGap, winLen)
    % 1) PCA 第一主成分
    [~, score] = pca(double(amp).', 'NumComponents', 1);
    % 2) 因果滑动平均 (窗长 K)
    filtered = filter(ones(1, K) / K, 1, double(score(:, 1)));
    % 3) 因果滑动样本方差 (窗长 L)
    localVar = movvar(filtered, [L - 1, 0], 1);
    % 4) 取下半 50% 方差均值作为静态基线，设阈值 theta = alpha * bgVar
    firstFull = K + L - 1;
    sortedVar = sort(localVar(firstFull:end));
    bgVar = mean(sortedVar(1:floor(numel(sortedVar) / 2)));
    localVar(1:firstFull - 1) = -inf;
    threshold = alpha * bgVar;

    % 5) 过阈值区间合并 + 居中定长 500 点
    edges = diff([false; localVar > threshold; false]);
    st = find(edges == 1);
    en = find(edges == -1) - 1;
    if isempty(st)
        spans = zeros(0, 2);
        return;
    end
    sep = find(st(2:end) - en(1:end-1) - 1 > mergeGap);
    st = st([1; sep + 1]);
    en = en([sep; numel(en)]);

    delta = en - st + 1 - winLen;
    st = st + sign(delta) .* floor(abs(delta) / 2);
    st = min(max(st, 1), numel(localVar) - winLen + 1);
    spans = [st, st + winLen - 1];
end
