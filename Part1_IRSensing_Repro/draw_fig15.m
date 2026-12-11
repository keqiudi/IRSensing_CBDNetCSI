function draw_fig15(resultDir,figureDir)
root = fileparts(fileparts(mfilename('fullpath')));
if nargin==0
    resultDir = fullfile(root,'results');
    figureDir = fullfile(root,'figures');
end
font = 'Times New Roman';
assert(any(strcmpi(listfonts,font)),'Times New Roman is unavailable');
stats = readtable(fullfile(resultDir,'mrc_classification_summary.csv'),'TextType','string');
ref = readtable(fullfile(resultDir,'senior_brother_ref.csv'),'TextType','string');
sinrs = [2 10 20 30];
ks = [1 10 35];
names = ["RF","KNN","CNN"];
colors = [0.20 0.38 0.58; 0.82 0.38 0.28; 0.16 0.56 0.50];
assert(all(isfinite(stats.accuracy_mean) & stats.accuracy_mean>=0 & ...
    stats.accuracy_mean<=1 & isfinite(stats.accuracy_sd) & stats.accuracy_sd>=0));

yLimits = [0.30 1.0];
yTicks = [0.4 0.6 0.8 1.0];
% Historical report scripts also call this renderer and retain their scale.
protocolPath = fullfile(resultDir,'30dB_K35','result.mat');
if isfile(protocolPath) && any(strcmp(who('-file',protocolPath),'protocol'))
    savedProtocol = load(protocolPath,'protocol');
    cfg = jsondecode(savedProtocol.protocol);
    if isfield(cfg,'version') && ismember(string(cfg.version),["4c","4d","4e","4f","4g","4h"])
        accuracy = stats(ismember(stats.classifier,names),:);
        assert(height(accuracy)==36);
        allLowerWhiskers = accuracy.accuracy_mean-accuracy.accuracy_sd;
        allUpperWhiskers = accuracy.accuracy_mean+accuracy.accuracy_sd;
        yLimits(1) = 0.25;
        if any(allLowerWhiskers<0.26)
            yLimits(1) = 0.20;
            yTicks = [0.2 yTicks];
        end
        if any(allLowerWhiskers<0.20)
            yLimits(1) = 0.15;
            yTicks = [0.2 0.4 0.6 0.8 1.0];
        end
        if any(allLowerWhiskers<0.15)
            yLimits(1) = 0.10;
            yTicks = [0.2 0.4 0.6 0.8 1.0];
        end
        assert(all(allLowerWhiskers>=yLimits(1) & allUpperWhiskers<=yLimits(2)), ...
            'At least one error bar lies outside the required shared y limits');
    end
end

fig = figure('Visible','off','Color','w','Units','pixels','Position',[50 50 1560 400]);
for panel = 1:numel(sinrs)
    sinr = sinrs(panel);
    ax = axes(fig,'Position',[0.058+(panel-1)*0.245 0.211 0.183 0.746], ...
        'Tag',sprintf('sinr_%d',sinr));
    style_axes(ax,font);
    set(ax,'YGrid','on','XGrid','off','GridColor',[0.82 0.82 0.82],'GridAlpha',0.75,'Layer','bottom');
    hold(ax,'on');
    values = zeros(3,3);
    spread = zeros(3,3);
    for model = 1:3
        for j = 1:3
            row = stats(stats.sinr_db==sinr & stats.classifier==names(model) & stats.k==ks(j),:);
            assert(height(row)==1);
            values(model,j) = row.accuracy_mean;
            spread(model,j) = row.accuracy_sd;
        end
    end
    lowerWhisker = values-spread;
    upperWhisker = values+spread;
    bars = bar(ax,values,'grouped','BaseValue',yLimits(1),'EdgeColor',[0.15 0.15 0.15], ...
        'LineWidth',0.6,'BarWidth',0.76);
    endpoints = zeros(3,3);
    for j = 1:3
        bars(j).FaceColor = colors(j,:);
        endpoints(:,j) = bars(j).XEndPoints(:);
        errorbar(ax,endpoints(:,j),values(:,j),spread(:,j),spread(:,j), ...
            'Color','k','LineStyle','none','CapSize',5,'LineWidth',0.65);
    end
    xlim(ax,[0.49 4.50]);
    ylim(ax,yLimits);
    xticks(ax,1:3);
    xticklabels(ax,names);
    yticks(ax,yTicks);
    ytickformat(ax,'%.1f');
    xlabel(ax,'Classification Model','FontName',font,'FontSize',13);
    ylabel(ax,'Classification Accuracy','FontName',font,'FontSize',13);
    letters = 'abcd';
    text(ax,0.5,-0.228,sprintf('(%c) SINR=%ddB.',letters(panel),sinr), ...
        'Units','normalized','HorizontalAlignment','center','VerticalAlignment','bottom', ...
        'FontName',font,'FontSize',14,'Interpreter','none','Clipping','off','Tag','sinr_caption');
    lg = legend(ax,bars,compose('K=%d',ks),'Location','southeast','FontName',font, ...
        'FontSize',9,'Box','on','Color','w','EdgeColor','k','AutoUpdate','off');
    lg.Tag = sprintf('legend_%d',sinr);
    lg.ItemTokenSize = [20 9];
    drawnow;
    assert(~legend_hits_marks(ax,lg,endpoints,values,lowerWhisker,upperWhisker), ...
        'Legend covers a bar or whisker at %d dB',sinr);
    fprintf('Figure 15 %d dB | y min %.2f | %d tops below axis | %d/%d lower/upper whiskers outside axis\n', ...
        sinr,yLimits(1),nnz(values<yLimits(1)),nnz(lowerWhisker<yLimits(1)),nnz(upperWhisker>yLimits(2)));
end
base = fullfile(figureDir,'fig15_sinr_k_classification');
save_checked_figure(fig,base,4,true);
close(fig);
saved = openfig([base '.fig'],'new','invisible');
assert(numel(findall(saved,'Type','legend'))==4);
for sinr = sinrs
    ax = findobj(saved,'Type','axes','Tag',sprintf('sinr_%d',sinr));
    assert(isscalar(ax) && strcmp(ax.Box,'on') && strcmp(ax.XGrid,'off') && strcmp(ax.YGrid,'on') && ...
        strcmp(ax.FontName,font) && isempty(ax.Title.String) && isempty(ax.Subtitle.String));
    assert(isequal(ax.YTick,yTicks) && isequal(ax.YLim,yLimits) && isequal(ax.Color,[1 1 1]));
    errorBars = findobj(ax,'Type','errorbar');
    assert(numel(errorBars)==3 && all(arrayfun(@(p) ...
        isequal(p.YNegativeDelta,p.YPositiveDelta),errorBars)));
    panel = find(sinrs==sinr);
    caption = findobj(ax,'Tag','sinr_caption');
    assert(isscalar(caption) && strcmp(caption.String,sprintf('(%c) SINR=%ddB.',letters(panel),sinr)));
    lg = findobj(saved,'Type','legend','Tag',sprintf('legend_%d',sinr));
    [~,order] = sort(arrayfun(@(p) p.XData(1),errorBars));
    whiskers = errorBars(order);
    x = cell2mat(arrayfun(@(p) p.XData(:),whiskers,'UniformOutput',false).');
    y = cell2mat(arrayfun(@(p) p.YData(:),whiskers,'UniformOutput',false).');
    savedLower = cell2mat(arrayfun(@(p) p.YData(:)-p.YNegativeDelta(:),whiskers,'UniformOutput',false).');
    savedUpper = cell2mat(arrayfun(@(p) p.YData(:)+p.YPositiveDelta(:),whiskers,'UniformOutput',false).');
    for j = 1:3
        for model = 1:3
            row = stats(stats.sinr_db==sinr & stats.k==ks(j) & stats.classifier==names(model),:);
            assert(abs(y(model,j)-row.accuracy_mean)<1e-12 && ...
                abs(y(model,j)-savedLower(model,j)-row.accuracy_sd)<1e-12);
        end
    end
    assert(isscalar(lg) && strcmp(lg.Location,'southeast') && ...
        ~legend_hits_marks(ax,lg,x,y,savedLower,savedUpper), ...
        'Saved legend covers a bar or whisker at %d dB',sinr);
end
close(saved);

if any(stats.classifier=="SVM")
    names(end+1) = "SVM";  % Legacy v2 replay still accepts the fourth classifier.
end
fig = figure('Visible','off','Color','w','Units','pixels','Position',[50 50 1280 430]);
layout = tiledlayout(fig,1,numel(names),'TileSpacing','compact','Padding','compact');
methods = ["preamble_csi","qualitymtx","power1_k60_meanPos"];
labels = [compose('K=%d',ks),"Disk preamble","Disk quality matrix (K=35)","Disk high power (K=60)"];
refStyles = {'--^','--s','--d'};
dataStyles = {'-o','-s','-d'};
refColors = [0.33 0.34 0.39; 0.53 0.37 0.63; 0.55 0.48 0.33];
for model = 1:numel(names)
    ax = nexttile(layout);
    style_axes(ax,font);
    hold(ax,'on');
    curves = gobjects(1,6);
    for j = 1:3
        scores = sortrows(stats(stats.classifier==names(model) & stats.k==ks(j),:),'sinr_db');
        assert(isequal(scores.sinr_db,sinrs.'));
        curves(j) = plot(ax,scores.sinr_db,scores.accuracy_mean,dataStyles{j},'Color',colors(j,:), ...
            'LineWidth',1.35,'MarkerSize',4,'MarkerFaceColor',colors(j,:));
    end
    for j = 1:3
        scores = sortrows(ref(ref.status=="ok" & ref.method==methods(j),:),'sinr_db');
        column = "accuracy_"+lower(names(model));
        curves(3+j) = plot(ax,scores.sinr_db,scores.(column),refStyles{j}, ...
            'Color',refColors(j,:),'LineWidth',1,'MarkerSize',4);
    end
    if model==1
        lg = legend(ax,curves,labels,'Orientation','horizontal','NumColumns',3, ...
            'Box','off','FontName',font,'FontSize',11,'AutoUpdate','off');
        lg.Layout.Tile = 'south';
    end
    xlim(ax,[1 31]);
    xticks(ax,[2 5 10 15 20 25 30]);
    ylim(ax,[0 1]);
    yticks(ax,0:0.2:1);
    ytickformat(ax,'%.1f');
    xlabel(ax,'SINR (dB)','FontName',font,'FontSize',13);
    if model==1
        ylabel(ax,'Classification Accuracy','FontName',font,'FontSize',13);
    end
    title(ax,names(model),'FontName',font,'FontSize',14,'FontWeight','normal');
end
save_checked_figure(fig,fullfile(figureDir,'fig15_sinr_curves'),numel(names));
close(fig);
end

function style_axes(ax,font)
set(ax,'FontName',font,'FontSize',11,'Color','w','XColor','k','YColor','k', ...
    'LineWidth',0.65,'Layer','top','TickDir','in','XMinorGrid','off','YMinorGrid','off');
box(ax,'on');
grid(ax,'off');
end

function overlaps = legend_hits_marks(ax,lg,x,top,lower,upper)
ax.Units = 'normalized';
lg.Units = 'normalized';
frame = ax.Position;
rect = lg.Position;
x = frame(1)+frame(3)*(x-ax.XLim(1))/diff(ax.XLim);
lower = frame(2)+frame(4)*(lower-ax.YLim(1))/diff(ax.YLim);
upper = frame(2)+frame(4)*(upper-ax.YLim(1))/diff(ax.YLim);
top = frame(2)+frame(4)*(top-ax.YLim(1))/diff(ax.YLim);
capMargin = 0.003;
barHalfWidth = min(diff(x,1,2),[],'all')/2;
whiskerOverlap = x+capMargin>=rect(1) & x-capMargin<=rect(1)+rect(3) & ...
    lower<=rect(2)+rect(4) & upper>=rect(2);
barOverlap = x+barHalfWidth>=rect(1) & x-barHalfWidth<=rect(1)+rect(3) & ...
    frame(2)<=rect(2)+rect(4) & top>=rect(2);
overlaps = any(whiskerOverlap | barOverlap,'all');
end
