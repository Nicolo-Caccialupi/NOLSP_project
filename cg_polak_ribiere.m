function [xk, fk, gradfk_norm, k, xseq, btseq, fkseq, gradfseq] = ...
    cg_polak_ribiere(x0, f, gradf, Hessf, alpha0, ...
    kmax, tolgrad, c1, rho, btmax)

farmijo = @(fk, alpha, c1_gradfk_pk) fk + alpha * c1_gradfk_pk;
n = size(x0,1);

xseq = zeros(length(x0), kmax); %sequence of x
fkseq = zeros(1, kmax); %sequence of values of f(x)
gradfseq = zeros(1, kmax); %sequence of the gradients of f(x)
btseq = zeros(1, kmax); %sequence of backtracks

xk = x0; %starting guess
fk = f(xk); 
f0 = fk; %starting evaluation of f

k = 0;
gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
grad0 = gradfk_norm;

d = abs(Hessf(xk));
C = spdiags(sqrt(d), 0, n, n);
M = C' * C;
yk = M \ (-gradfk);
pk = yk;

while k < kmax && gradfk_norm >= tolgrad
    alpha = alpha0;
    xnew = xk + alpha * pk;
    fnew = f(xnew);
    c1_gradfk_pk = c1 * gradfk' * pk;
    bt = 0;

    while bt < btmax && fnew > farmijo(fk, alpha, c1_gradfk_pk)
        alpha = rho * alpha;
        xnew = xk + alpha * pk;
        fnew = f(xnew);
        bt = bt + 1;
    end

    if bt == btmax && fnew > farmijo(fk, alpha, c1_gradfk_pk)
        warning(['ATTENTION: armijo NOT satisfied after all BT steps (iteration ', ...
            num2str(k), ')!'])
        break
    end

    gradfk_old = gradfk;
    yk_old = yk;

    xk = xnew;
    fk = fnew;
    gradfk = gradf(xk);
    gradfk_norm = norm(gradfk);
    
    d = abs(Hessf(xk)); %as the hessian is diagonal, the chol decomposition is just its square root
    C = spdiags(sqrt(d), 0, n, n);
    M = C' * C;
    yk = M \ (-gradfk); %find yk that solves M*yk = -gradfk
    %update beta with polak-ribière, then use it to update pk
    betak = (gradfk' * (yk - yk_old)) / (gradfk_old' * yk_old);
    pk = yk + betak * pk;

    %if pk is not a descent direction, just go back to yk
    if gradfk' * pk >= 0
        pk = yk;
    end

    k = k + 1;  %increase the count of k
    xseq(:, k) = xk;  %add the computed x,bt,fk,gradf to their respective sequences
    btseq(k)=bt;
    fkseq(k)=fk;
    gradfseq(k) = gradfk_norm;
end

%cut the sequences to their right size
xseq = xseq(:, 1:k);
btseq = btseq(1:k);
fkseq = fkseq(1:k);
gradfseq = gradfseq(1:k);
%append at the beginning of each sequence the starting value
xseq = [x0, xseq];
fkseq = [f0, fkseq];
gradfseq = [grad0, gradfseq];
end