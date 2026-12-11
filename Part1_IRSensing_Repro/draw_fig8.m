function draw_fig8
root = fileparts(fileparts(mfilename('fullpath')));
font = 'Times New Roman';
assert(any(strcmpi(listfonts,font)),'Times New Roman is unavailable');
ks = [1 5 25 35];
panels = 'abcd';
lineColor = [0.00 0.447 0.741];
limits = [0 1.05];
ticks = 0:0.2:1.0;
for sinr = [10 2]
    data = load(fullfile(root,'data',sprintf('fig8_%ddB.mat',sinr)));
    [hasK,columns] = ismember(ks,data.ks);
    assert(all(hasK),'Figure 8 data is missing a requested K value');
    waveform = data.waveform(:,columns);
    assert(all(isfinite(waveform) & waveform >= limits(1) & waveform <= limits(2),'all'), ...
        'Figure 8 at %d dB has samples outside the shared limits',sinr);
    relPackets = data.packets - data.packets(1) + 1;
    lastPacket = max(relPackets);
    packetTicks = 1000:1000:4000;
    if lastPacket > 4500
        packetTicks(end+1) = 5000;
    end
    fig = figure('Visible','off','Color','w','Units','pixels','Position',[50 50 1440 350]);
    for j = 1:numel(ks)
        % The normalized positions give each panel a 245-by-245 pixel frame.
        ax = axes(fig,'Position',[0.065+(j-1)*0.242 0.25 0.17 0.70]);
        plot(ax,relPackets,waveform(:,j),'Color',lineColor,'LineWidth',0.5);
        set(ax,'FontName',font,'FontSize',11,'Color','w','XColor','k','YColor','k', ...
            'TickDir','in','LineWidth',0.5,'XMinorGrid','off','YMinorGrid','off');
        box(ax,'on');
        grid(ax,'off');
        ylim(ax,limits);
        yticks(ax,ticks);
        xlim(ax,[1 max(lastPacket,packetTicks(end))]);
        xticks(ax,packetTicks);
        caption = sprintf('(%c) K = %d',panels(j),ks(j));
        xlabel(ax,{'The packet index';caption}, ...
            'FontName',font,'FontSize',13,'Interpreter','none');
        ylabel(ax,'Real Part','FontName',font,'FontSize',13);
        ax.YAxis.Exponent = 0;
        ax.XAxis.Exponent = 0;
    end
    base = fullfile(root,'figures',sprintf('fig8_%ddB_different_K_csi',sinr));
    save_checked_figure(fig,base,4);
    saved = openfig([base '.fig'],'new','invisible');
    savedAxes = flipud(findall(saved,'Type','axes'));
    for j = 1:numel(ks)
        ax = savedAxes(j);
        line = findobj(ax,'Type','line');
        assert(isequal(ax.YLim,limits) && isequal(ax.YTick,ticks) && ...
            isequal(line.Color,lineColor) && line.LineWidth==0.5);
        assert(isequal(line.XData(:),relPackets(:)) && isequal(line.YData(:),waveform(:,j)));
    end
    fprintf('Figure 8 %d dB: %d points, range [%.8f, %.8f], zero clipped\n', ...
        sinr,numel(waveform),min(waveform,[],'all'),max(waveform,[],'all'));
    close(saved);
    close(fig);
end
end
