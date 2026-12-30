/*
 * CONRAD is developed as an Open Source project under the GNU General Public License (GPL).
 */
package edu.stanford.rsl.tutorial.test;

import static org.junit.Assert.assertEquals;

import java.util.ArrayList;

import org.junit.Test;

import edu.stanford.rsl.conrad.geometry.shapes.simple.PointND;
import edu.stanford.rsl.conrad.geometry.splines.SurfaceUniformCubicBSpline;

/**
 * The orientation of a surface spline must not depend on how the surface is placed in space. The OpenCL
 * phantom renderers discard surfaces with a wrong orientation.
 */
public class SurfaceOrientationTest {

	private static final int ALONG = 9, AROUND = 13;

	/** Tube along a curve that rises, bends over and comes down again if bend is not 0. */
	private static ArrayList<PointND> tube(double bend, boolean reverseRings, boolean reverseLength) {
		ArrayList<PointND> list = new ArrayList<PointND>();
		for (int i = 0; i < ALONG; i++) {
			double s = (reverseLength ? ALONG - 1 - i : i) / (ALONG - 1.0);
			double angle = bend * s;
			for (int j = 0; j < AROUND; j++) {
				double phi = 2 * Math.PI * j / (AROUND - 1) * (reverseRings ? -1 : 1);
				double r = 40 + 8 * Math.cos(phi);
				if (bend == 0) list.add(new PointND(r, 8 * Math.sin(phi), 60 * s));
				else list.add(new PointND(r * Math.cos(angle), 8 * Math.sin(phi), r * Math.sin(angle)));
			}
		}
		return list;
	}

	private static boolean orientation(ArrayList<PointND> points) {
		return new SurfaceUniformCubicBSpline(points, knots(ALONG), knots(AROUND)).isClockwise();
	}

	private static double[] knots(int n) {
		double[] k = new double[n + 4];
		for (int i = 0; i < k.length; i++) k[i] = Math.min(1, Math.max(0, (i - 3.0) / (n - 3.0)));
		return k;
	}

	/** Cyclic permutations of the axes are rotations. */
	private static ArrayList<PointND> rotate(ArrayList<PointND> points, int times) {
		ArrayList<PointND> list = new ArrayList<PointND>();
		for (PointND p : points) list.add(new PointND(p.get(times % 3), p.get((times + 1) % 3), p.get((times + 2) % 3)));
		return list;
	}

	private static ArrayList<PointND> upsideDown(ArrayList<PointND> points) {
		ArrayList<PointND> list = new ArrayList<PointND>();
		for (PointND p : points) list.add(new PointND(p.get(0), -p.get(1), -p.get(2)));
		return list;
	}

	@Test
	public void rotationKeepsOrientation() {
		for (double bend : new double[] {0, 1, 3, 4.5}) {
			boolean expected = orientation(tube(bend, false, false));
			for (int i = 1; i < 3; i++)
				assertEquals("bend " + bend + " rotation " + i, expected, orientation(rotate(tube(bend, false, false), i)));
			assertEquals("bend " + bend + " upside down", expected, orientation(upsideDown(tube(bend, false, false))));
		}
	}

	@Test
	public void reversingOneDirectionFlipsOrientation() {
		for (double bend : new double[] {0, 1, 3, 4.5}) {
			boolean expected = orientation(tube(bend, false, false));
			assertEquals("bend " + bend + " rings", !expected, orientation(tube(bend, true, false)));
			assertEquals("bend " + bend + " length", !expected, orientation(tube(bend, false, true)));
			assertEquals("bend " + bend + " both", expected, orientation(tube(bend, true, true)));
		}
	}

	@Test
	public void downwardTubeKeepsItsPreviousOrientation() {
		// XCat surfaces are mostly stacked downwards. The renderers rely on this convention:
		// counterclockwise rings that are stacked downwards are not clockwise.
		assertEquals(false, orientation(tube(0, false, true)));
	}
}
