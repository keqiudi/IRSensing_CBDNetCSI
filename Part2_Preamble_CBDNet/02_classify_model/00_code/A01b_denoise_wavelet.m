% A01b_denoise_wavelet.m
% 在 V3 同一套 {10dB,5dB,2dB}_raw 动作窗上执行小波降噪（db4 5层分解 + VisuShrink 软阈值，对称延拓）
% 输入:  02_action_windows\<sinr>_raw\test{2,3,4}\windows_single\*_WIN (52x500 single)
% 输出:  02_action_windows\<sinr>_wavelet\test{2,3,4}\windows_single\*_WIN (52x500 single)

clear; clc;

v3Root   = 'E:\kqd\科研\Base\CSI_Denoising\02_classify_model';
sinrList = {'10dB', '5dB', '2dB'};
testDirs = {'test2', 'test3', 'test4'};

oldMode = dwtmode('status', 'nodisp');
restoreMode = onCleanup(@() dwtmode(oldMode, 'nodisp'));
dwtmode('sym', 'nodisp');

for sIdx = 1:numel(sinrList)
    sinrTag = sinrList{sIdx};
    inRoot  = fullfile(v3Root, '02_action_windows', [sinrTag '_raw']);
    outRoot = fullfile(v3Root, '02_action_windows', [sinrTag '_wavelet']);

    if ~isfolder(inRoot)
        fprintf('[skip] 尚未生成 %s_raw 窗口目录\n', sinrTag);
        continue;
    end
    if isfolder(outRoot) && numel(dir(fullfile(outRoot, 'test*', 'windows_single', '*_WIN'))) == 2196
        fprintf('[skip] 02_action_windows\\%s_wavelet 已有完整 2196 窗口，跳过。\n', sinrTag);
        continue;
    end
    if isfolder(outRoot)
        rmdir(outRoot, 's');
    end
    mkdir(outRoot);

    totalWins = 0;
    t0 = tic;
    for t = 1:numel(testDirs)
        volName   = testDirs{t};
        inWinDir  = fullfile(inRoot,  volName, 'windows_single');
        outWinDir = fullfile(outRoot, volName, 'windows_single');
        mkdir(outWinDir);

        winFiles = dir(fullfile(inWinDir, '*_WIN'));
        [~, ord] = sort({winFiles.name});
        winFiles = winFiles(ord);

        for k = 1:numel(winFiles)
            fn = winFiles(k).name;
            fid = fopen(fullfile(inWinDir, fn), 'r');
            raw = fread(fid, 'single');
            fclose(fid);
            win52 = reshape(raw, 52, 500); % 52 x 500

            dec = mdwtdec('r', double(win52), 5, 'db4', 'mode', 'sym');
            finest = dec.cd{1};
            thr = median(abs(finest - median(finest, 2)), 2) * (sqrt(2 * log(size(win52, 2))) / 0.6744897501960817);
            for lv = 1:numel(dec.cd)
                c = dec.cd{lv};
                dec.cd{lv} = sign(c) .* max(abs(c) - thr, 0);
            end
            den52 = single(mdwtrec(dec));

            fidOut = fopen(fullfile(outWinDir, fn), 'w');
            fwrite(fidOut, den52(:), 'single');
            fclose(fidOut);
            totalWins = totalWins + 1;
        end
    end
    fprintf('=== A01b_denoise_wavelet 完成 [%s]：共处理 %d 个 52x500 窗口 (耗时 %.1fs) ===\n', ...
        sinrTag, totalWins, toc(t0));
end
