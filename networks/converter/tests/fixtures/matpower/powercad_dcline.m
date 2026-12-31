function mpc = powercad_dcline
%POWERCAD_DCLINE  7-bus 230 kV case with DC lines, written for PowerCAD's tests.
%   Four DC lines (one out of service) with loss coefficients and DC line
%   costs, generators with capability-curve columns, branch angle limits,
%   rateB/rateC ratings and piecewise-linear generator costs.

%% MATPOWER Case Format : Version 2
mpc.version = '2';

%%-----  Power Flow Data  -----%%
%% system MVA base
mpc.baseMVA = 100;

%% bus data
%	bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
mpc.bus = [
	1	3	0	0	0	0	1	1.03	0	230	1	1.1	0.9;
	2	2	0	0	0	0	1	1.02	0	230	1	1.1	0.9;
	3	2	0	0	0	0	1	1	0	230	1	1.1	0.9;
	4	1	80	25	0	0	1	1	0	230	1	1.1	0.9;
	5	1	60	20	0	0	1	1	0	230	1	1.1	0.9;
	6	1	110	40	0	0	1	1	0	230	1	1.1	0.9;
	7	1	0	0	0	0	1	1	0	230	1	1.1	0.9;
];

%% generator data
%	bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin	Pc1	Pc2	Qc1min	Qc1max	Qc2min	Qc2max	ramp_agc	ramp_10	ramp_30	ramp_q	apf
mpc.gen = [
	1	0	0	200	-100	1.03	100	1	300	0	0	0	0	0	0	0	0	0	0	0	0;
	2	90	0	120	-60	1.02	100	1	150	20	0	150	-50	50	-25	25	0	0	0	0	0;
	3	60	0	80	-40	1	100	1	100	10	0	100	-40	40	-20	20	0	0	0	0	0;
];

%% branch data
%	fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status	angmin	angmax
mpc.branch = [
	1	4	0.008	0.07	0.12	250	300	300	0	0	1	-360	360;
	4	5	0.02	0.10	0.18	150	180	180	0	0	1	-360	360;
	5	6	0.03	0.16	0.30	150	180	180	0	0	1	-360	360;
	6	2	0.006	0.06	0.10	250	300	300	0	0	1	-30	30;
	2	7	0.012	0.09	0.16	200	240	240	0	0	1	-360	360;
	7	3	0.01	0.08	0.14	150	180	180	0	0	1	-360	360;
	3	4	0.025	0.12	0.22	150	180	180	0	0	1	-360	360;
	5	7	0.03	0.15	0.27	120	150	150	0	0	1	-360	360;
];

%%-----  OPF Data  -----%%
%% generator cost data
%	1	startup	shutdown	n	x1	y1	...	xn	yn
mpc.gencost = [
	1	0	0	3	0	0	150	3300	300	7200;
	1	0	0	3	20	500	80	2100	150	4600;
	1	0	0	2	10	400	100	3400	0	0;
];

%%-----  DC Line Data  -----%%
%	fbus	tbus	status	Pf	Pt	Qf	Qt	Vf	Vt	Pmin	Pmax	QminF	QmaxF	QminT	QmaxT	loss0	loss1
mpc.dcline = [
	3	6	1	12	11.26	0	0	1.02	1	0	20	-10	10	-10	10	0.5	0.02;
	4	7	1	5	5	0	0	1	0.99	0	10	-5	5	-5	5	0	0;
	5	6	0	0	0	0	0	1	1	0	10	-5	5	-5	5	0	0;
	6	4	1	8	7.68	0	0	1.01	1	0	15	-8	8	-8	8	0	0.04;
];

%% DC line cost data
%	2	startup	shutdown	n	c(n-1)	...	c0
mpc.dclinecost = [
	2	0	0	2	0	0;
	2	0	0	2	1.5	0;
	2	0	0	2	0	0;
	2	0	0	2	4.2	0;
];
