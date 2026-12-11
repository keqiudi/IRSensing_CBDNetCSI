function save_checked_figure(fig,base,expectedAxes,fullCanvas)
% Export and verify both artifact formats before closing the source.
if nargin==4 && fullCanvas
    fig.PaperPositionMode = 'auto';
    fig.InvertHardcopy = 'off';
    print(fig,[base '.png'],'-dpng','-r300');
else
    exportgraphics(fig,[base '.png'],'Resolution',300,'BackgroundColor','white');
end
savefig(fig,[base '.fig']);
img = imread([base '.png']);
assert(size(img,1)>900 && size(img,2)>1000, 'Unexpected export dimensions');
gray = double(img(:,:,1));
assert(nnz(gray < 245)>0.008*numel(gray), 'PNG is effectively blank');
info = imfinfo([base '.png']);
assert(strcmp(info.ResolutionUnit,'meter') && ...
    all(abs([info.XResolution info.YResolution]*0.0254-300)<1), ...
    'PNG resolution is not 300 DPI');
copy = openfig([base '.fig'],'new','invisible');
cleanup = onCleanup(@() close(copy)); %#ok<NASGU>
axesList = findall(copy,'Type','axes');
assert(numel(axesList)==expectedAxes, 'Unexpected number of axes');
fprintf('Verified %s | %d x %d | %.0f DPI | %d axes\n',base, ...
    info.Width,info.Height,info.XResolution*0.0254,numel(axesList));
end
