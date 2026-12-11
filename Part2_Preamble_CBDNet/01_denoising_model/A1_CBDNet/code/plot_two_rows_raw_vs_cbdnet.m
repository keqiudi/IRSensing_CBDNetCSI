% plot_two_rows_raw_vs_cbdnet.m
% 生成上下两张完美对齐的 MATLAB 波形对比图：
%   上图：2 dB Raw | 5 dB Raw | 10 dB Raw | 30 dB Clean
%   下图（4列对齐版）：2 dB CBDNet | 5 dB CBDNet | 10 dB CBDNet | 30 dB CBDNet
%   下图（3列版备用）：2 dB CBDNet | 5 dB CBDNet | 10 dB CBDNet
function plot_two_rows_raw_vs_cbdnet(matPath, scIdx, outDir)
    S = load(matPath);
    blueCol = [0.0000, 0.4470, 0.7410];

    row1 = {
        double(S.raw_2dB(scIdx, :)),  '(a) 2 dB Raw';
        double(S.raw_5dB(scIdx, :)),  '(b) 5 dB Raw';
        double(S.raw_10dB(scIdx, :)), '(c) 10 dB Raw';
        double(S.raw_30dB(scIdx, :)), '(d) 30 dB Clean (Ref)'
    };

    row2_4 = {
        double(S.den_2dB(scIdx, :)),  '(a) 2 dB CBDNet';
        double(S.den_5dB(scIdx, :)),  '(b) 5 dB CBDNet';
        double(S.den_10dB(scIdx, :)), '(c) 10 dB CBDNet';
        double(S.den_30dB(scIdx, :)), '(d) 30 dB CBDNet'
    };

    row2_3 = row2_4(1:3, :);

    render_strip(row1,   blueCol, fullfile(outDir, 'fig_csi_row1_raw_2_5_10_30dB.png'),   fullfile(outDir, 'fig_csi_row1_raw_2_5_10_30dB.fig'),   4);
    render_strip(row2_4, blueCol, fullfile(outDir, 'fig_csi_row2_cbdnet_2_5_10_30dB.png'), fullfile(outDir, 'fig_csi_row2_cbdnet_2_5_10_30dB.fig'), 4);
    render_strip(row2_3, blueCol, fullfile(outDir, 'fig_csi_row2_cbdnet_2_5_10dB.png'),    fullfile(outDir, 'fig_csi_row2_cbdnet_2_5_10dB.fig'),    3);
end

function render_strip(panels, lineCol, outPng, outFig, nCols)
    if nCols == 4
        figW = 13.6;
        leftM = 0.052; rightM = 0.018; gapX = 0.052;
    else
        figW = 10.3;
        leftM = 0.068; rightM = 0.022; gapX = 0.068;
    end
    fig = figure('Color', 'w', 'Units', 'inches', 'Position', [0.5, 0.5, figW, 3.15], 'Visible', 'off');
    axW = (1.0 - leftM - rightM - (nCols-1)*gapX) / nCols;
    axY = 0.255;
    axH = 0.695;

    for i = 1:nCols
        y = panels{i, 1};
        x = 1:numel(y);
        axX = leftM + (i-1)*(axW + gapX);
        ax = axes('Parent', fig, 'Position', [axX, axY, axW, axH]);
        plot(ax, x, y, 'Color', lineCol, 'LineWidth', 0.65);

        xlim(ax, [0, 5000]);
        ylim(ax, [0.0, 1.05]);
        xticks(ax, [1000, 2000, 3000, 4000, 5000]);
        yticks(ax, [0.2, 0.4, 0.6, 0.8, 1.0]);

        set(ax, ...
            'FontName', 'Times New Roman', ...
            'FontSize', 10.5, ...
            'Box', 'on', ...
            'TickDir', 'in', ...
            'LineWidth', 0.8, ...
            'XColor', [0.15, 0.15, 0.15], ...
            'YColor', [0.15, 0.15, 0.15]);

        ylabel(ax, 'Real Part', 'FontName', 'Times New Roman', 'FontSize', 11.5);
        xlabel(ax, {'The packet index', panels{i, 2}}, 'FontName', 'Times New Roman', 'FontSize', 11.5);
    end

    exportgraphics(fig, outPng, 'Resolution', 300, 'BackgroundColor', 'white');
    savefig(fig, outFig);
    close(fig);
    fprintf('SAVED: %s\n', outPng);
end
