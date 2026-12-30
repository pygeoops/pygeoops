"""Tests for centerline."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import shapely
import shapely.plotting
import test_helper
from shapely.geometry.base import BaseGeometry

import pygeoops
from pygeoops._centerline import (
    _remove_short_branches,
    _remove_short_branches_notempty,
)

# Define the box tests here so they can be used in both the box test + the array test.
box_tests = [
    (
        "input: rectangle, output: line",
        "POLYGON ((0 0, 0 2, 10 2, 10 0, 0 0))",
        "LINESTRING (1 1, 9 1)",
    ),
    (
        "input: square, output: line",
        "POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0))",
        "LINESTRING (5 0, 5 10)",
    ),
]


@pytest.mark.parametrize("test, poly_wkt, expected_centerline_wkt", box_tests)
@pytest.mark.parametrize("input_0dim_array", [True, False])
def test_centerline_box(
    tmp_path: Path,
    test: str,
    poly_wkt: str,
    input_0dim_array: bool,
    expected_centerline_wkt: str,
):
    """Some test with simple boxes."""
    poly = shapely.from_wkt(poly_wkt)

    # Test
    if input_0dim_array:
        centerline = pygeoops.centerline(np.array(poly))
    else:
        centerline = pygeoops.centerline(poly)
    assert centerline is not None
    assert isinstance(centerline, BaseGeometry)
    output_path = tmp_path / f"test_centerline_box_{test}.png"
    test_helper.plot([poly, centerline], output_path)
    assert centerline.wkt == expected_centerline_wkt, f"test descr: {test}"


@pytest.mark.parametrize("input_type", ["geoseries", "ndarray", "list"])
def test_centerline_box_geometries(tmp_path: Path, input_type):
    """Test processing an array of polygons."""
    # Prepare test data
    input = [shapely.from_wkt(box_tests[0][1]), shapely.from_wkt(box_tests[1][1])]

    start_idx = 0
    if input_type == "geoseries":
        # For geoseries, also check if the indexers are retained!
        start_idx = 5
        input = gpd.GeoSeries(
            input, index=[index + start_idx for index in range(len(input))]
        )
    elif input_type == "ndarray":
        input = np.array(input)  # type: ignore[assignment]

    # Run test
    result = pygeoops.centerline(input)

    # Check result
    assert result is not None
    if input_type == "geoseries":
        assert isinstance(result, gpd.GeoSeries)
    else:
        assert isinstance(result, np.ndarray)
    for test_idx, box_test in enumerate(input):
        output_path = tmp_path / f"{__name__}{box_test.wkt}.png"
        test_helper.plot(
            [result[start_idx + test_idx], input[start_idx + test_idx]], output_path
        )
        assert result[start_idx + test_idx].wkt == box_tests[test_idx][2]


def test_centerline_None_geometry():
    assert pygeoops.centerline(None) is None

    # None elements in array input are preserved
    result = pygeoops.centerline([None, shapely.box(0, 0, 10, 10)])
    assert isinstance(result, np.ndarray)
    assert result[0] is None
    assert isinstance(result[1], shapely.LineString)


def test_centerline_empty_geometry():
    result = pygeoops.centerline(shapely.Polygon())
    assert isinstance(result, shapely.LineString)
    assert result.is_empty


@pytest.mark.parametrize(
    "test, min_branch_length, poly_wkt, "
    "expected_centerline_wkt, expected_centerline_extend_wkt",
    [
        (
            "elleptical shape, resulted in small branch not being removed",
            0.0,
            "POLYGON ((0 1, 1 3.25, 2 4.5, 3 5.75, 3.5 6.25, 5 3.25, 3.75 1.75, 2.5 0.5, 1 0, 0 1))",  # noqa: E501
            "MULTILINESTRING ((3.2641509433962264 3.3726415094339623, 3.7916666666666665 5.458333333333333), (3.2641509433962264 3.3726415094339623, 3.34375 3.359375), (1.375 1.375, 3.2641509433962264 3.3726415094339623))",  # noqa: E501
            "MULTILINESTRING ((3.2641509433962264 3.3726415094339623, 4.878048780487804 3.1036585365853644), (3.2641509433962264 3.3726415094339623, 3.8266583229036297 5.5966833541927405), (0.5244235436893204 0.4755764563106795, 3.2641509433962264 3.3726415094339623))",  # noqa: E501
        ),
        (
            "elleptical shape, resulted in small branch not being removed",
            -1.0,
            "POLYGON ((0 1, 1 3.25, 2 4.5, 3 5.75, 3.5 6.25, 5 3.25, 3.75 1.75, 2.5 0.5, 1 0, 0 1))",  # noqa: E501
            "LINESTRING (1.375 1.375, 3.7916666666666665 5.458333333333333)",
            "LINESTRING (0.7243589743589742 0.2756410256410258, 3.8481308411214954 5.553738317757009)",  # noqa: E501
        ),
        (
            "fancy L shape, output: L-ish line",
            0.0,
            "POLYGON ((0 0, 0 8, -2 10, 4 10, 2 8, 2 2, 10 2, 10 0, 0 0))",
            "MULTILINESTRING ((8.87687074829932 0.9829931972789112, 9.2 1.5), (8.87687074829932 0.9829931972789112, 9.166666666666666 0.5), (1.1367816091954022 1.1160919540229888, 8.87687074829932 0.9829931972789112), (1 8.75, 3.25 9.75), (1 8.75, 1.1367816091954022 1.1160919540229888), (0.833333333333333 0.8, 1.1367816091954022 1.1160919540229888), (-1.25 9.75, 1 8.75))",  # noqa: E501
            "MULTILINESTRING ((8.87687074829932 0.9829931972789112, 9.5125 2), (8.87687074829932 0.9829931972789112, 9.466666666666667 0), (1.1367816091954022 1.1160919540229888, 8.87687074829932 0.9829931972789112), (1 8.75, 3.8125000000000004 10), (1 8.75, 1.1367816091954022 1.1160919540229888), (0.0653333333333331 0, 1.1367816091954022 1.1160919540229888), (-1.8124999999999996 10, 1 8.75))",  # noqa: E501
        ),
        (
            "fancy L shape, output: L-ish line",
            -1.0,
            "POLYGON ((0 0, 0 8, -2 10, 4 10, 2 8, 2 2, 10 2, 10 0, 0 0))",
            "MULTILINESTRING ((1 8.75, 1.1367816091954022 1.1160919540229888, 8.87687074829932 0.9829931972789112), (1 8.75, 3.25 9.75), (-1.25 9.75, 1 8.75))",  # noqa: E501
            "MULTILINESTRING ((1 8.75, 1.1367816091954022 1.1160919540229888, 10 0.9636798399806034), (1 8.75, 3.8125000000000004 10), (-1.8124999999999996 10, 1 8.75))",  # noqa: E501
        ),
        (
            "L shape, output: L line",
            -1.0,
            "POLYGON ((0 0, 0 10, 2 10, 2 2, 10 2, 10 0, 0 0))",
            "LINESTRING (1 9, 1 1, 9 1)",
            "LINESTRING (1 10, 1 1, 10 1)",
        ),
        (
            "sliver (2mx3nm)",
            -1.0,
            "POLYGON ((64440.00000007346534403 218000.00000000279396772, 64438.00000007345079212 218000.00000000279396772, 64438.00000007345079212 218000.00000000311410986, 64440.00000007346534403 218000.00000000311410986, 64440.00000007346534403 218000.00000000279396772))",  # noqa: E501
            "LINESTRING (64438.00000007345 218000.00000000297, 64440.000000073465 218000.00000000297)",  # noqa: E501
            "LINESTRING (64438.00000007345 218000.00000000297, 64440.000000073465 218000.00000000297)",  # noqa: E501
        ),
        (
            "narrow poly (100kmx1m)",
            -1.0,
            "POLYGON ((0 0, 25000 0, 50000 0, 75000 0, 100000 0, 100000 1, 0 1, 0 0))",
            "LINESTRING (1250 0.5, 98750 0.5)",
            "LINESTRING (0 0.5, 100000 0.5)",
        ),
        (
            "points very close together",
            -1.0,
            "POLYGON ((116.28333282694416 40.00080645611787, 116.28339197890558 40.000688451583976, 116.28344990480007 40.00057289298457, 116.28360281358535 40.000353086732694, 116.28387467568555 40.000076798205235, 116.28398132163106 39.999984181062196, 116.28398135868984 39.99998412391061, 116.2839814280179 39.999984088530866, 116.28404774551952 39.99992632109312, 116.28430367280144 39.99973825519397, 116.2843944123716 39.99967212217683, 116.28439441919758 39.9996721136192, 116.28439443069314 39.99967210882053, 116.28463443069316 39.99949710897383, 116.28463443483709 39.99949710377589, 116.284634441818 39.99949710086081, 116.28478354181797 39.99938835095605, 116.28478452931236 39.99938711189437, 116.28478616133688 39.99938637400061, 116.2848432113369 39.99934182403832, 116.28484328133382 39.99934172907095, 116.28484340375283 39.99934167339791, 116.28536844023414 39.99892957589323, 116.28551412651535 39.998815789637646, 116.28671405430087 39.9979184903838, 116.28670472229507 39.99793948740504, 116.28670000042321 39.997954711301944, 116.28666000042324 39.99817471133864, 116.28665931852157 39.99817946595933, 116.28659950254068 39.998747717832735, 116.28654978328663 39.999055977253725, 116.28654958182572 39.99905731597655, 116.2863595818257 40.000417316151555, 116.28635990014789 40.00041887486223, 116.28635923019162 40.000420366725315, 116.28634990781505 40.00052291288156, 116.28631777843181 40.00061930106655, 116.28625700012654 40.00068007941316, 116.28608583743564 40.00079989341281, 116.28586472769199 40.0008352710125, 116.28581492013079 40.00085454218105, 116.28578436403508 40.00089030865483, 116.28578198787234 40.000922841672555, 116.28622980044125 40.000922841672555, 116.28640948500247 40.000797062591985, 116.28642234265145 40.00078631995827, 116.28650234265145 40.0007063200171, 116.2865212141385 40.00067653372378, 116.28656121413852 40.000556533759706, 116.2865643049646 40.00054184029621, 116.28657416607889 40.00043336804856, 116.2867638597298 39.9990755610446, 116.2868137518696 39.998766229821996, 116.28681342564228 39.99876444174787, 116.28681421663467 39.99876274101585, 116.28687396559599 39.9981951259485, 116.28691211944891 39.9979852798008, 116.28694592702394 39.9979092127861, 116.28717328212629 39.99758572569767, 116.28770982361726 39.99718367558446, 116.28803871622819 39.99694342851578, 116.28804256069155 39.99694047467563, 116.28820416069156 39.9968098747843, 116.28820483969291 39.996808915495194, 116.28820603435094 39.99680832117699, 116.28853443435095 39.996528921403076, 116.28854422828272 39.99651922949903, 116.28873422828268 39.996299229645814, 116.28873838666239 39.996294003640394, 116.28886716595927 39.99611778304137, 116.28886885672262 39.99611267991918, 116.28887300000302 39.9961084793765, 116.28891800000302 39.996023479415136, 116.28891813369742 39.99602265434311, 116.28891877096947 39.99602198137401, 116.2890037709695 39.995851981447544, 116.28906377094216 39.995731981554115, 116.28907377092894 39.99571198158917, 116.28907461076832 39.99570581783317, 116.28907834652075 39.99570032100081, 116.28913334652074 39.99551032105057, 116.28913332575151 39.99550995607025, 116.28913354234619 39.99550963060107, 116.28913618971484 39.995500100076356, 116.28871861814577 39.995500100076356, 116.28868327007278 39.99561321394175, 116.28868333812096 39.995615157397644, 116.28868223193071 39.995616907134206, 116.28867735650314 39.995636408848874, 116.28865864951372 39.995706560076194, 116.28863652499982 39.995759658929096, 116.28858848152777 39.99585266334279, 116.28858835558802 39.99585349838607, 116.28858771901345 39.99585418306149, 116.28855603931748 39.99591922924854, 116.28841372756791 39.99611846581413, 116.28807334709794 39.99645884653334, 116.28752056358519 39.996875399018236, 116.2875201460702 39.99687594261553, 116.28751943577669 39.99687626153862, 116.28690018035714 39.9973569047347, 116.28510277044172 39.99869817054737, 116.28510123969627 39.998700141436885, 116.28509871044673 39.99870136837376, 116.28502023318882 39.998766617425794, 116.28458069199121 39.99913071456925, 116.28453059839013 39.99917203810803, 116.28430825082552 39.999351683967355, 116.2841644596424 39.99946076702761, 116.28407430768047 39.999529147992746, 116.28364060672135 39.99984225977975, 116.28363912355066 39.99984409959511, 116.28363670957856 39.99984522040944, 116.28353702037447 39.99992491080807, 116.28353701753682 39.999924913076114, 116.2835370147544 39.99992491530034, 116.28345382555025 39.99999140568792, 116.28344318971158 40.00000135336017, 116.28324318971158 40.00022135351222, 116.28323654181176 40.0002296745823, 116.28307593146019 40.00046028506514, 116.28307168325652 40.00046712235719, 116.28299168325651 40.00061273277705, 116.28291168322463 40.000758343254944, 116.28290497374033 40.00077563474906, 116.2828701089502 40.000922841672555, 116.28328466738583 40.000922841672555, 116.28333282694416 40.00080645611787))",  # noqa: E501
            "MULTILINESTRING ((116.28314683363098 40.00073675140698, 116.28345139119284 40.00020971835117, 116.28382772381009 39.999872980381724, 116.28665080101528 39.99772583042836, 116.28682179808315 39.99770909646187), (116.28682179808315 39.99770909646187, 116.28851935255203 39.996305700463246, 116.28886900927085 39.995690480077684), (116.28611784729902 40.00090817127428, 116.28644826917842 40.000585552079094, 116.28682179808315 39.99770909646187))",  # noqa: E501
            "MULTILINESTRING ((116.28303929730674 40.000922841672555, 116.28345139119284 40.00020971835117, 116.28382772381009 39.999872980381724, 116.28665080101528 39.99772583042836, 116.28682179808315 39.99770909646187), (116.28682179808315 39.99770909646187, 116.28851935255203 39.996305700463246, 116.28897721057263 39.995500100076356), (116.28610282209085 40.000922841672555, 116.28644826917842 40.000585552079094, 116.28682179808315 39.99770909646187))",  # noqa: E501
        ),
        (
            "became GeometryCollection",
            -2.0,
            "POLYGON ((188875 235891, 188875 235890.99999999092, 188874.99999999703 235890.99999999686, 188874.99999999546 235891, 188875 235891))",  # noqa: E501
            "LINESTRING (188875 235891, 188875 235891)",
            "LINESTRING (188875 235891, 188875 235891)",
        ),
    ],
)
def test_centerline_poly(
    tmp_path: Path,
    test: str,
    min_branch_length: float,
    poly_wkt: str,
    expected_centerline_wkt: str,
    expected_centerline_extend_wkt: str,
):
    """More complicated polygon tests.

    Includes tests on extend=True as this makes it easier to compare both options in the
    output plots.
    """
    poly = shapely.from_wkt(poly_wkt)
    assert poly.is_valid
    centerline = pygeoops.centerline(poly, min_branch_length=min_branch_length)
    assert centerline is not None
    assert isinstance(centerline, BaseGeometry)
    output_path = tmp_path / f"test_centerline_poly_{test}_{min_branch_length}.png"
    test_helper.plot([poly, centerline], output_path)
    assert centerline.equals_exact(
        shapely.from_wkt(expected_centerline_wkt), tolerance=1e-6
    ), f"test descr: {test}, {min_branch_length}, with extend=False"
    centerline = None

    # Test same input polygons with extend=True
    centerline_extend = pygeoops.centerline(
        poly, min_branch_length=min_branch_length, extend=True
    )
    assert centerline_extend is not None
    assert isinstance(centerline_extend, BaseGeometry)
    output_path = (
        tmp_path / f"test_centerline_poly_{test}_{min_branch_length}_extend.png"
    )
    test_helper.plot([poly, centerline_extend], output_path)
    assert centerline_extend.equals_exact(
        shapely.from_wkt(expected_centerline_extend_wkt), tolerance=1e-6
    ), f"test descr: {test}, {min_branch_length}, with extend=True"


@pytest.mark.parametrize(
    "poly_wkt",
    [
        "Polygon ((139770.26822331376024522 188334.00010800323798321, 139769.5 188338.01162790699163452, 139769.5 188338.3723930635896977, 139769.5 188338.5, 139769.81343283582828008 188338.5, 139770.375 188339.375, 139772.39924806414637715 188340.26989983080420643, 139770.26822331376024522 188334.00010800323798321),(139769.75256541155977175 188338.40516005983226933, 139769.75256541153066792 188338.40516005983226933, 139769.75256541153066792 188338.4051600598031655, 139769.75256541155977175 188338.40516005983226933))",  # noqa: E501
        "Polygon ((178951.875 232219.875, 178937.875 232223.875, 178933.125 232234.125, 178930.125 232238.125, 178916.375 232270.125, 178913.375 232282.625, 178913.375 232286.23988888890016824, 178913.375 232287.625, 178911.375 232290.625, 178911.2054976865183562 232290.82441448644385673, 178907.125 232295.625, 178905.125 232300.125, 178903.125 232303.375, 178912.375 232308.375, 178918.125 232297.375, 178918.85213925343123265 232295.53897338511887938, 178918.85200000001350418 232295.51199999998789281, 178918.85213925343123265 232295.53897338508977555, 178921.44179962016642094 232289.00008095911471173, 178921.84463567720376886 232287.98291991505539045, 178928.125 232272.125, 178929.125 232271.625, 178929.125 232266.625, 178931.375 232262.625, 178933.875 232256.875, 178937.875 232251.125, 178938.375 232248.875, 178939.375 232248.125, 178945.125 232237.625, 178951.875 232219.875))",  # noqa: E501
    ],
)
def test_centerline_gave_errors(poly_wkt):
    """Test centerline on a polygon that gave an error before a fix was applied."""
    poly = shapely.from_wkt(poly_wkt)
    assert poly.is_valid

    centerline = pygeoops.centerline(poly)
    assert centerline is not None


@pytest.mark.parametrize("densify_distance", [9, 3.884847166975124])
def test_centerline_extend_gave_errors(densify_distance):
    """Test centerline with extend that gave an error before a fix was applied.

    - densify distance=9 resulted in segmentize returning an empty geometry.
    - densify distance=3.884847166975124 resulted in a geometry that was not valid.
    """
    poly_wkt = "Polygon ((201339.625 216496.375, 201330.125 216502.125, 201334.625 216505.625, 201348.125 216514.375, 201339.01432334355195053 216508.46993179674609564, 201339.10899999999674037 216508.48199999998905696, 201340.86999999999534339 216508.17499999998835847, 201342.46199999999953434 216507.36400000000139698, 201343.7440000000060536 216506.1190000000060536, 201344.60300000000279397 216504.55100000000675209, 201344.96299999998882413 216502.79999999998835847, 201344.79000000000814907 216501.02100000000791624, 201344.75351527496241033 216500.93368024443043396, 201339.625 216496.375))"  # noqa: E501
    poly = shapely.from_wkt(poly_wkt)
    assert poly.is_valid

    centerline = pygeoops.centerline(
        poly, densify_distance=densify_distance, extend=True
    )
    assert centerline is not None


@pytest.mark.parametrize(
    "simplifytolerance, densify_distance, min_branch_length",
    [
        # Default densify computes average_width early; simplifytolerance reuses it
        (-0.1, -1, -1),
        (0.5, -1, -1),
        # densify_distance=0 and min_branch_length=0: average_width computed at
        # simplifytolerance step (covers line 224)
        (-0.1, 0, 0),
    ],
)
def test_centerline_simplifytolerance(
    simplifytolerance, densify_distance, min_branch_length
):
    """Test centerline with positive and negative simplifytolerance.

    Negative values trigger automatic tolerance calculation based on average width.
    """
    poly = shapely.from_wkt("POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0))")
    centerline = pygeoops.centerline(
        poly,
        simplifytolerance=simplifytolerance,
        densify_distance=densify_distance,
        min_branch_length=min_branch_length,
    )
    assert centerline is not None
    assert isinstance(centerline, BaseGeometry)


@pytest.mark.parametrize(
    "line, min_branch_length, expected_is_input",
    [
        # LineString input is returned as-is
        (shapely.LineString([(0, 0), (10, 0)]), 5.0, True),
        # min_branch_length <= 0 returns input as-is
        (
            shapely.MultiLineString([[(0, 0), (10, 0)], [(5, 0), (5, 5)]]),
            0.0,
            True,
        ),
        # None input returns None
        (None, 5.0, True),
    ],
)
def test_centerline_remove_short_branches_early_return(
    line, min_branch_length, expected_is_input
):
    """Test _remove_short_branches early return cases."""
    result = _remove_short_branches(
        line, min_branch_length=min_branch_length, remove_one_by_one=True
    )
    if line is None:
        assert result is None
    elif expected_is_input:
        assert result is line


def test_centerline_remove_short_branches_standalone():
    """Test _remove_short_branches with standalone lines (no adjacency)."""
    # Create a MultiLineString with two disjoint lines
    # Neither shares endpoints, so both are standalone and should be kept
    line1 = shapely.LineString([(0, 0), (5, 0)])
    line2 = shapely.LineString([(10, 10), (15, 10)])
    multiline = shapely.MultiLineString([line1, line2])

    result = _remove_short_branches(
        multiline, min_branch_length=1.0, remove_one_by_one=True
    )
    assert result is not None
    # Both lines are standalone (no shared endpoints), so both should be kept
    assert isinstance(result, shapely.MultiLineString | shapely.LineString)


def test_centerline_remove_short_branches_notempty_fallback():
    """Test _remove_short_branches_notempty falls back to original when empty."""
    # Create a MultiLineString where all lines could be removed
    line1 = shapely.LineString([(0, 0), (10, 0)])
    line2 = shapely.LineString([(5, 0), (5, 0.5)])  # Very short branch
    multiline = shapely.MultiLineString([line1, line2])

    # With a high min_branch_length, branches would be removed
    # but _remove_short_branches_notempty ensures non-empty result
    result = _remove_short_branches_notempty(multiline, min_branch_length=10.0)
    assert result is not None
    assert not result.is_empty
