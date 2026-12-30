
Development
===========

The source code can be found on the |pygeoops git repository|.

If you want to do feature requests or file bug reports, that's the place to 
be as well.

Create development environment
------------------------------

The first step would be to fork the |pygeoops git repository|.

If you don't have the conda package manager installed yet, here is a link to the 
`miniforge installer`_


Then you'll need to create a new conda environment with the necessary 
dependencies::

    conda env create -f environment-dev.yml
    conda activate pygeoops-dev


Now you should be able to run the code.

Release process
---------------

When preparing a new pygeoops release, work through these steps:

1. Bump ``pygeoops/version.txt`` to the new version.
2. Update ``CHANGELOG.md``: move the unreleased entries into a new section
   with the release date (replacing the ``yyyy-mm-dd`` placeholder).
3. Tag the release (``v*``) and publish the GitHub release. Pushing the tag
   triggers the PyPI publish workflow
   (``.github/workflows/release_tag_to_pypi.yml``); publishing the release
   triggers the Zenodo GitHub integration, which archives the release and
   mints a new version DOI.
4. Update ``CITATION.cff``. This step is easy to forget: the DOI is
   version-pinned, so the file goes stale at every release.

   - ``version``: the new version (must match ``pygeoops/version.txt``)
   - ``date-released``: the release date (YYYY-MM-DD)
   - ``doi``: the new Zenodo version DOI, of the form
     ``10.5281/zenodo.<record-id>``. The DOI only exists after the GitHub
     release is published, so this is a follow-up commit. Find the new record
     in the Zenodo deposit or in the `all-versions list`_ of concept record
     20099987.
   - Check that ``license`` still matches ``LICENSE.txt`` (BSD-3-Clause).

5. Commit the ``CITATION.cff`` update.

.. _miniforge installer : https://github.com/conda-forge/miniforge#miniforge3
.. _all-versions list : https://zenodo.org/search?q=parent.id%3A20099987&f=allversions%3Atrue

.. |pygeoops git repository| raw:: html

   <a href="https://github.com/pygeoops/pygeoops" target="_blank">pygeoops git repository</a>
