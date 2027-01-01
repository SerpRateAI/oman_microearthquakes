% radiation spectrum

% frequency
f  = logspace(0,3,1000);
om = 2*pi*f;

% hammer shot source spectrum
% sh(t) = A exp ((t-t_0)^2/(2*tau_h^2));
% Sh(f) ~ exp(-omega^2*tau_h^2/2)
tau_h = 0.002;
Sh  = exp(-om.^2*tau_h^2/2);
Uh  = Sh/max(Sh); % far field displacement proportional to source time function.

figure(1);
loglog(f, Uh,'linew',1.5);

% moment dipole, a coef =  sin(om*d*g/2/c);
tau_c = 0.001; % source duration of crack volume change.
d     = 0.01; % volume source separation distance
g     = 1;    % direcitonal cosine (n .dot gamma)
c     = 300;  % seismic wave speed.

coef  = abs(sin(om*d*g/2/c));
Uc  = exp(-om.^2*tau_c^2/2).*coef;
Uc  = Uc/max(Uc);
hold on;
loglog(f, Uc,'linew',1.5);
hold off;
xlabel('Frequency (Hz)');
ylabel('Normalized amplitude');
legend({'hammer shot','event'});
set(gca,'fontsize',20);
xlim([10, 500]);
ylim([1e-3, 1])
grid on;