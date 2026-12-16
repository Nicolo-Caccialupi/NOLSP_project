function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    modified_newton_backtrack_fd_eg_aH(x0, f, gradf, h_hess, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax)
% Modified Newton with backtracking. Same iteration as modified_newton_backtrack.
% Exact gradient, approximated Hessian (_eg_aH).
%
% h_hess is the forward-difference step for the Hessian.
% The Hessian of the non-diagonal assignment function is cyclic tridiagonal,
% so it is the Jacobian of
% gradf: columns with disjoint nonzero rows are perturbed together, then
% H is replaced by (H + H')/2.

Hessf = @(x) fd_hess_problem76_from_grad(x, gradf, h_hess);
[xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    modified_newton_backtrack(x0, f, gradf, Hessf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax, beta, cholmax);
end

function H = fd_hess_problem76_from_grad(x, gradf, h)
x = x(:);
n = length(x);
g0 = gradf(x);
g0 = g0(:);

colors = color_cyclic_tridiag(n);
ncolors = max(colors);

ii = zeros(3 * n, 1);
jj = zeros(3 * n, 1);
vv = zeros(3 * n, 1);
pos = 0;

for c = 1:ncolors
    v = zeros(n, 1);
    v(colors == c) = 1;
    gp = gradf(x + h * v);
    gp = gp(:);
    dg = (gp - g0) / h;

    cols = find(colors == c);
    m = numel(cols);
    rm = cols - 1;
    rm(rm < 1) = n;
    rp = cols + 1;
    rp(rp > n) = 1;

    ii(pos + (1:m)) = cols;
    jj(pos + (1:m)) = cols;
    vv(pos + (1:m)) = dg(cols);
    pos = pos + m;

    ii(pos + (1:m)) = rm;
    jj(pos + (1:m)) = cols;
    vv(pos + (1:m)) = dg(rm);
    pos = pos + m;

    % n = 2: x_{j-1} and x_{j+1} coincide. sparse would add the two copies.
    keep = (rp ~= rm) & (rp ~= cols);
    m2 = nnz(keep);
    if m2 > 0
        ii(pos + (1:m2)) = rp(keep);
        jj(pos + (1:m2)) = cols(keep);
        vv(pos + (1:m2)) = dg(rp(keep));
        pos = pos + m2;
    end
end

H = sparse(ii(1:pos), jj(1:pos), vv(1:pos), n, n);
H = (H + H') / 2;
end

function colors = color_cyclic_tridiag(n)
% Columns at cycle distance 1 or 2 share a nonzero row, so they take different colors.
persistent cache_n cache_colors
if ~isempty(cache_n) && cache_n == n
    colors = cache_colors;
    return
end

colors = zeros(n, 1);
for j = 1:n
    used = false(1, 8);
    for dist = 1:2
        k = j - dist;
        if k < 1
            k = k + n;
        end
        if colors(k) > 0
            used(colors(k)) = true;
        end
        k = j + dist;
        if k > n
            k = k - n;
        end
        if colors(k) > 0
            used(colors(k)) = true;
        end
    end
    c = find(~used, 1, 'first');
    if isempty(c)
        c = numel(used) + 1;
    end
    colors(j) = c;
end

cache_n = n;
cache_colors = colors;
end
