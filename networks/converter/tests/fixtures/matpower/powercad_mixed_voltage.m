function mpc = powercad_mixed_voltage
%POWERCAD_MIXED_VOLTAGE  7-bus, two-voltage-level case written for PowerCAD's tests.
%   A 132 kV loop feeds a 33 kV area through an off-nominal transformer and a
%   branch without a tap ratio between the two voltage levels; a second 132 kV
%   circuit is a phase shifter. Bus 7 has two units, one branch is out of
%   service, and the slack unit has a startup cost.

%% MATPOWER Case Format : Version 2
mpc.version = '2';

%%-----  Power Flow Data  -----%%
%% system MVA base
mpc.baseMVA = 100;

%% bus data
%	bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
mpc.bus = [
	1	3	0	0	0	0	1	1.02	0	132	1	1.1	0.9;
	2	2	40	15	0	0	1	1	0	132	1	1.1	0.9;
	3	1	60	20	0	0	1	1	0	132	1	1.1	0.9;
	4	1	0	0	0	0	1	1	0	33	1	1.1	0.9;
	5	1	25	10	0	12	1	1	0	33	1	1.1	0.9;
	6	1	30	12	0	0	1	1	0	33	1	1.1	0.9;
	7	2	10	4	0	0	1	1	0	33	1	1.1	0.9;
];

%% generator data
%	bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin
mpc.gen = [
	1	0	0	150	-60	1.02	100	1	250	0;
	2	50	0	40	-20	1.01	100	1	80	0;
	7	15	0	10	-5	1	30	1	20	0;
	7	5	0	5	-5	1	10	1	10	0;
];

%% branch data
%	fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status	angmin	angmax
mpc.branch = [
	1	2	0.01	0.08	0.04	150	0	0	0	0	1	-360	360;
	2	3	0.012	0.09	0.045	150	0	0	0	0	1	-360	360;
	1	3	0.015	0.11	0.05	150	0	0	0	0	1	-360	360;
	1	3	0.004	0.12	0	100	0	0	0	3	1	-360	360;	% phase shifter
	3	4	0.002	0.10	0	100	0	0	0.975	0	1	-360	360;	% off-nominal tap
	2	6	0.003	0.12	0	80	0	0	0	0	1	-360	360;	% no tap, 132 to 33 kV
	4	5	0.03	0.06	0.004	60	0	0	0	0	1	-360	360;
	5	6	0.04	0.08	0.004	60	0	0	0	0	1	-360	360;
	6	7	0.03	0.07	0.003	60	0	0	0	0	1	-360	360;
	4	7	0.05	0.09	0.004	60	0	0	0	0	0	-360	360;	% out of service
];

%%-----  OPF Data  -----%%
%% generator cost data
%	2	startup	shutdown	n	c(n-1)	...	c0
mpc.gencost = [
	2	500	0	3	0.01	20	0;
	2	0	0	3	0.02	25	0;
	2	0	0	3	0	30	0;
	2	0	0	3	0	35	0;
];

%% bus names
mpc.bus_name = {
	'North 132';
	'East 132';
	'South 132';
	'South 33';
	'Mill 33';
	'Town 33';
	'Hydro 33';
};
