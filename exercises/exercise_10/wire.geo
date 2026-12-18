// Wire with a constriction in the middle (dimensionless lengths).
// Same style as the meshing tutorial: points -> lines -> line loop -> plane surface -> extrude.
// Parameters with DefineConstant can be changed from outside (gmsh -setnumber, or gmsh.parser.setNumber in Python).
DefineConstant[
  L  = 10.0,   // length of the wire (x direction)
  w  = 2.0,    // width of the wire (y direction)
  t  = 1.0,    // thickness of the wire (z direction)
  wc = 0.5,    // width in the narrowest part of the constriction
  lc = 1.0,    // length of the narrow part
  lt = 2.0,    // length of the tapered transitions
  cl = 0.4,    // mesh size far from the constriction
  clc = 0.1    // mesh size in the constriction
];

x1 = (L - lc)/2 - lt;    // taper starts
x2 = (L - lc)/2;         // narrow part starts
x3 = (L + lc)/2;         // narrow part ends
x4 = (L + lc)/2 + lt;    // taper ends

// outline of the wire in the plane z = 0 (counter-clockwise)
Point(1)  = {0,  -w/2,  0, cl};
Point(2)  = {x1, -w/2,  0, cl};
Point(3)  = {x2, -wc/2, 0, clc};
Point(4)  = {x3, -wc/2, 0, clc};
Point(5)  = {x4, -w/2,  0, cl};
Point(6)  = {L,  -w/2,  0, cl};
Point(7)  = {L,   w/2,  0, cl};
Point(8)  = {x4,  w/2,  0, cl};
Point(9)  = {x3,  wc/2, 0, clc};
Point(10) = {x2,  wc/2, 0, clc};
Point(11) = {x1,  w/2,  0, cl};
Point(12) = {0,   w/2,  0, cl};

For i In {1:11}
  Line(i) = {i, i+1};
EndFor
Line(12) = {12, 1};

Line Loop(1) = {1:12};
Plane Surface(1) = {1};

// extrude the outline by the thickness t: out[0] = top face, out[1] = volume, out[2..13] = side faces (one per line)
out[] = Extrude{0, 0, t} {Surface{1};};

// physical groups: the names become mesh.boundaries / mesh.subdomains in scikit-fem
Physical Surface("left")  = {out[13]};   // side face of line 12 (x = 0): first contact
Physical Surface("right") = {out[7]};    // side face of line 6  (x = L): second contact
Physical Volume("wire")   = {out[1]};
